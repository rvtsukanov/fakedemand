import time

import numpy as np
import pandas as pd
import pytest

from factor_constructor_server import (
    app,
    _dataset_store,
    _LGB_OK,
    _SKLEARN_OK,
)


def _make_minimal_state():
    """Small but realistic state used across tests."""
    return {
        "factors": {
            "scenarios": [
                {
                    "id": "base",
                    "name": "Base scenario",
                    "pipeline": [
                        {
                            "id": "sales",
                            "params": {"level": 100.0, "scale": 10.0},
                        }
                    ],
                }
            ],
            "dateLeft": "2022-01-01",
            "dateRight": "2022-01-15",
            "dateFreq": "D",
        },
        "hier": {
            "hierarchies": [
                {
                    "id": "h1",
                    "name": "product",
                    "n": 1,
                    "tree": [
                        {
                            "id": "p1",
                            "name": "Product 1",
                            "weight": 1.0,
                            "children": [],
                        }
                    ],
                }
            ]
        },
        "groups": {
            "standardGroup": {
                "factorId": "base",
                "distributionId": None,
                "paramDistributions": {},
                "paramDistParams": {},
            },
            "groups": [],
        },
    }


@pytest.fixture
def client():
    return app.test_client()


@pytest.fixture(autouse=True)
def clear_dataset_store():
    _dataset_store.clear()
    yield
    _dataset_store.clear()


def test_dataset_generate_memory_with_transforms_and_splits(client):
    state = _make_minimal_state()

    resp = client.post(
        "/api/dataset/generate",
        json={
            "state": state,
            "config": {
                "mode": "memory",
                "name": "ds_mem",
                "format": "csv",
                "splits": {
                    "val_mode": "sequential",
                    "train_end": "2022-01-10",
                    "val_end": "2022-01-13",
                },
                "selected_columns": ["date", "sales"],
                "derived_columns": [
                    {
                        "name": "log_sales",
                        "expression": "np.log1p(df['sales'])",
                    }
                ],
                "column_config": {
                    "sales": {"fillna": "zero", "dtype": "float"},
                },
                "calendar_features": ["day_of_week", "month"],
            },
        },
    )

    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["mode"] == "memory"
    assert data["name"] == "ds_mem"
    assert "ds_mem" in _dataset_store

    df = _dataset_store["ds_mem"]
    assert not df.empty
    # Selected + derived + calendar + split column should be present
    for col in ("date", "sales", "log_sales", "day_of_week", "month", "__split__"):
        assert col in df.columns
    # Splits should have at least some train and val rows
    assert (df["__split__"] == "train").any()
    assert (df["__split__"] == "val").any()


def test_dataset_generate_disk_csv_format(client):
    state = _make_minimal_state()

    resp = client.post(
        "/api/dataset/generate",
        json={
            "state": state,
            "config": {
                "mode": "disk",
                "format": "csv",
                "splits": {},
                "selected_columns": None,
            },
        },
    )

    assert resp.status_code == 200
    assert resp.mimetype.startswith("text/csv")
    body = resp.data.decode("utf-8")
    # CSV header should include at least date and sales columns
    assert "date" in body.splitlines()[0]
    assert "sales" in body.splitlines()[0]


@pytest.mark.skipif(not _SKLEARN_OK, reason="scikit-learn is not installed")
def test_models_train_linear_regression_on_memory_dataset(client):
    # First, generate dataset in memory
    state = _make_minimal_state()
    gen_resp = client.post(
        "/api/dataset/generate",
        json={
            "state": state,
            "config": {
                "mode": "memory",
                "name": "ds_lr",
                "format": "csv",
                "splits": {},
            },
        },
    )
    assert gen_resp.status_code == 200
    assert "ds_lr" in _dataset_store

    # Then, train a simple linear regression model on that dataset
    train_resp = client.post(
        "/api/models/train",
        json={
            "dataset": "ds_lr",
            "model_type": "linear_regression",
            "target": "sales",
            # Let backend auto-detect features
            "features": [],
            "forecast_horizon": 1,
            "calendar_features": [],
            "future_features": [],
            "params": {"fit_intercept": True},
            "loss": "mse",
            "metrics": ["mse", "mae"],
        },
    )

    assert train_resp.status_code == 200
    payload = train_resp.get_json()
    run_id = payload["run_id"]

    # Poll status until training completes (should be fast on tiny dataset)
    for _ in range(50):
        status_resp = client.get(f"/api/models/status/{run_id}")
        assert status_resp.status_code == 200
        status = status_resp.get_json()
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)

    assert status["status"] == "completed"
    assert status["metrics_history"]
    last_entry = status["metrics_history"][-1]
    assert "train" in last_entry
    assert "mse" in last_entry["train"]


def test_models_train_moving_average_baseline(client):
    # Generate dataset in memory
    state = _make_minimal_state()
    gen_resp = client.post(
        "/api/dataset/generate",
        json={
            "state": state,
            "config": {
                "mode": "memory",
                "name": "ds_ma",
                "format": "csv",
                "splits": {},
            },
        },
    )
    assert gen_resp.status_code == 200
    assert "ds_ma" in _dataset_store

    # Train moving average model (does not require sklearn/lightgbm)
    train_resp = client.post(
        "/api/models/train",
        json={
            "dataset": "ds_ma",
            "model_type": "moving_average",
            "target": "sales",
            "forecast_horizon": 1,
            "params": {"window_size": 3},
            "loss": "mse",
            "metrics": ["mse", "mae"],
        },
    )
    assert train_resp.status_code == 200
    payload = train_resp.get_json()
    run_id = payload["run_id"]

    # Moving average training is fast; poll briefly in case of scheduler delay
    for _ in range(20):
        status_resp = client.get(f"/api/models/status/{run_id}")
        assert status_resp.status_code == 200
        status = status_resp.get_json()
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert status["status"] == "completed"
    assert status["metrics_history"]


@pytest.mark.skipif(not _LGB_OK, reason="lightgbm is not installed")
def test_models_train_lightgbm_with_horizon_and_calendar(client):
    # Generate dataset in memory with a split and calendar features
    state = _make_minimal_state()
    gen_resp = client.post(
        "/api/dataset/generate",
        json={
            "state": state,
            "config": {
                "mode": "memory",
                "name": "ds_lgb",
                "format": "csv",
                "splits": {
                    "val_mode": "sequential",
                    "train_end": "2022-01-10",
                    "val_end": "2022-01-13",
                },
                "calendar_features": ["day_of_week"],
            },
        },
    )
    assert gen_resp.status_code == 200
    assert "ds_lgb" in _dataset_store

    # Train LightGBM with forecast horizon > 1 to exercise _expand_for_horizons
    train_resp = client.post(
        "/api/models/train",
        json={
            "dataset": "ds_lgb",
            "model_type": "lightgbm",
            "target": "sales",
            "features": [],
            "forecast_horizon": 3,
            "calendar_features": ["day_of_week"],
            "future_features": [],
            "params": {
                "n_estimators": 20,
                "learning_rate": 0.1,
                "max_depth": -1,
                "num_leaves": 15,
            },
            "loss": "mse",
            "metrics": ["mse", "mae"],
        },
    )

    assert train_resp.status_code == 200
    payload = train_resp.get_json()
    run_id = payload["run_id"]

    # Poll status until completion
    for _ in range(100):
        status_resp = client.get(f"/api/models/status/{run_id}")
        assert status_resp.status_code == 200
        status = status_resp.get_json()
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)

    assert status["status"] == "completed"
    assert status["metrics_history"]

