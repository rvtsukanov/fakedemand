"""
Core fit logic: prepare train/val data and fit model (LR, LightGBM, moving average).
No MLflow or in-memory store — pure (model_obj, metrics_history).
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .calendar import add_calendar_features, expand_for_horizons
from .metrics import compute_ml_metrics

# Optional ML backends
try:
    from sklearn.linear_model import LinearRegression as _LR
    _SKLEARN_OK = True
except ImportError:
    _LR = None
    _SKLEARN_OK = False

try:
    import lightgbm as lgb
    _LGB_OK = True
except ImportError:
    lgb = None
    _LGB_OK = False


def prepare_and_fit(
    df: pd.DataFrame,
    model_type: str,
    target: str,
    features: List[str],
    params: Dict[str, Any],
    loss: str = "mse",
    metrics_requested: Optional[List[str]] = None,
    forecast_horizon: int = 1,
    calendar_features: Optional[List[str]] = None,
    future_features: Optional[List[str]] = None,
    random_state: Optional[int] = None,
) -> Tuple[Any, List[Dict[str, Any]]]:
    """
    Prepare train/val from df (by __split__ or 80/20), add calendar/horizon,
    fit model, return (model_obj, metrics_history).

    model_obj: fitted sklearn/LGB model or dict for moving_average.
    metrics_history: list of {"iteration": int, "train": {...}, "val": {...}}.
    """
    if metrics_requested is None:
        metrics_requested = ["mse", "mae"]
    all_metrics = list(set(metrics_requested) | {loss})

    if calendar_features:
        df = add_calendar_features(df, calendar_features, date_col="date")

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not in dataset")

    if not features and model_type != "moving_average":
        skip = {target, "__split__", "date"}
        features = [c for c in df.columns if c not in skip]
    if not features and model_type != "moving_average":
        raise ValueError("No feature columns found in dataset")

    if forecast_horizon > 1 and model_type != "moving_average":
        future_features = [f for f in (future_features or []) if f in df.columns and f != target]
        df = expand_for_horizons(df, target, forecast_horizon, future_features=future_features, date_col="date")
        if "horizon" not in features:
            features = features + ["horizon"]

    needed = [target] + features if model_type != "moving_average" else [target]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if "__split__" in df.columns:
        df_train = df[df["__split__"] == "train"].copy()
        df_val = df[df["__split__"] == "val"].copy()
    else:
        n = int(len(df) * 0.8)
        df_train = df.iloc[:n].copy()
        df_val = df.iloc[n:].copy()

    df_train = df_train.dropna(subset=needed)
    df_val = df_val.dropna(subset=needed)
    if len(df_train) == 0:
        raise ValueError("No training rows after removing NaN")

    metrics_history: List[Dict[str, Any]] = []

    if model_type == "moving_average":
        window = max(1, int(params.get("window_size", 7)))
        y_train = df_train[target].values.astype(float)
        y_pred_tr = pd.Series(y_train).shift(1).rolling(window=window, min_periods=1).mean().values
        entry: Dict[str, Any] = {
            "iteration": 1,
            "train": compute_ml_metrics(y_train, y_pred_tr, all_metrics),
        }
        if len(df_val):
            y_val = df_val[target].values.astype(float)
            full = np.concatenate([y_train, y_val])
            full_pred = pd.Series(full).shift(1).rolling(window=window, min_periods=1).mean().values
            entry["val"] = compute_ml_metrics(y_val, full_pred[len(y_train) :], all_metrics)
        metrics_history.append(entry)
        model_obj = {"type": "moving_average", "window": window}
        return model_obj, metrics_history

    # Encode categoricals for LR/LGB
    for col in features:
        if not pd.api.types.is_numeric_dtype(df_train[col]):
            all_vals = pd.concat([df_train[col], df_val[col]]) if len(df_val) else df_train[col]
            cat = pd.Categorical(all_vals)
            df_train[col] = pd.Categorical(df_train[col], categories=cat.categories).codes
            if len(df_val):
                df_val[col] = pd.Categorical(df_val[col], categories=cat.categories).codes

    X_train = df_train[features].values.astype(float)
    y_train = df_train[target].values.astype(float)
    X_val = df_val[features].values.astype(float) if len(df_val) else None
    y_val = df_val[target].values.astype(float) if len(df_val) else None

    if model_type == "linear_regression":
        if not _SKLEARN_OK or _LR is None:
            raise RuntimeError("scikit-learn is not installed")
        model = _LR(fit_intercept=params.get("fit_intercept", True))
        model.fit(X_train, y_train)
        entry = {
            "iteration": 1,
            "train": compute_ml_metrics(y_train, model.predict(X_train), all_metrics),
        }
        if X_val is not None:
            entry["val"] = compute_ml_metrics(y_val, model.predict(X_val), all_metrics)
        metrics_history.append(entry)
        return model, metrics_history

    if model_type == "lightgbm":
        if not _LGB_OK or lgb is None:
            raise RuntimeError("lightgbm is not installed")
        n_est = max(1, int(params.get("n_estimators", 100)))
        lgb_params = {
            "n_estimators": n_est,
            "learning_rate": float(params.get("learning_rate", 0.1)),
            "max_depth": int(params.get("max_depth", -1)),
            "num_leaves": int(params.get("num_leaves", 31)),
            "verbose": -1,
            "n_jobs": -1,
            "random_state": random_state,
        }
        obj_map = {"mse": "regression", "mae": "regression_l1", "rmse": "regression"}
        lgb_params["objective"] = obj_map.get(loss, "regression")
        model = lgb.LGBMRegressor(**lgb_params)
        interval = max(1, n_est // 50)

        def _lgb_cb(env):
            it = env.iteration
            if it % interval != 0 and it != n_est - 1:
                return
            booster = env.model
            tr_pred = booster.predict(X_train)
            e = {
                "iteration": it + 1,
                "train": compute_ml_metrics(y_train, tr_pred, all_metrics),
            }
            if X_val is not None:
                e["val"] = compute_ml_metrics(y_val, booster.predict(X_val), all_metrics)
            metrics_history.append(e)

        _lgb_cb.order = 100  # type: ignore[attr-defined]
        model.fit(X_train, y_train, callbacks=[_lgb_cb])
        return model, metrics_history

    raise ValueError(f"Unknown model_type: {model_type}")
