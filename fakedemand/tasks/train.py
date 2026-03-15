"""
Celery app and train_model_task for async ML training.
Worker: celery -A fakedemand.tasks.train worker -Q train -l info
"""

import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List

try:
    from celery import Celery
except ImportError as e:
    raise ImportError("celery is required for async training. Install with: pip install celery[redis]") from e

from fakedemand.training import load_dataset, prepare_and_fit, validate_uri_allowlist

# Config from env
BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", BROKER_URL)
DATASET_URI_ALLOWLIST = os.getenv("DATASET_URI_ALLOWLIST", "")  # comma-separated or empty = allow all
MODEL_OUTPUT_URI_PREFIX = os.getenv("MODEL_OUTPUT_URI_PREFIX", "file:///tmp/fakedemand_models")
TRAIN_SOFT_TIME_LIMIT = int(os.getenv("TRAIN_TASK_SOFT_TIME_LIMIT", "3600"))
TRAIN_TIME_LIMIT = int(os.getenv("TRAIN_TASK_TIME_LIMIT", "3900"))

def _allowlist_prefixes() -> List[str]:
    if not DATASET_URI_ALLOWLIST.strip():
        return []
    return [p.strip() for p in DATASET_URI_ALLOWLIST.split(",") if p.strip()]

celery_app = Celery(
    "fakedemand_tasks",
    broker=BROKER_URL,
    backend=RESULT_BACKEND,
)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_default_queue="train",
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_time_limit=TRAIN_TIME_LIMIT,
    task_soft_time_limit=TRAIN_SOFT_TIME_LIMIT,
)


def _save_model_artifact(
    model_obj: Any,
    metadata: Dict[str, Any],
    output_base_uri: str,
    task_id: str,
) -> str:
    """Write model.pkl and metadata.json under output_base_uri/task_id/. Returns model_uri (dir)."""
    import joblib
    import fsspec

    base = output_base_uri.rstrip("/")
    dir_uri = f"{base}/{task_id}"
    model_path = f"{dir_uri}/model.pkl"
    meta_path = f"{dir_uri}/metadata.json"

    # Ensure parent dir exists for file://
    if dir_uri.startswith("file://"):
        from pathlib import Path
        Path(dir_uri.replace("file://", "", 1)).mkdir(parents=True, exist_ok=True)

    with fsspec.open(model_path, "wb") as f:
        joblib.dump(model_obj, f)

    with fsspec.open(meta_path, "wb") as f:
        f.write(json.dumps(metadata, indent=2).encode("utf-8"))

    return dir_uri


@celery_app.task(bind=True)
def train_model_task(self, payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run training from dataset_uri and config. Returns result dict with
    ok, task_id, model_uri, metrics, duration_sec; or ok=False, error, error_code.
    """
    task_id = self.request.id
    started = time.time()

    def fail(code: str, msg: str) -> Dict[str, Any]:
        return {
            "ok": False,
            "task_id": task_id,
            "error": msg,
            "error_code": code,
            "duration_sec": round(time.time() - started, 2),
        }

    # 1. Validate payload
    dataset_uri = payload.get("dataset_uri")
    if not dataset_uri or not isinstance(dataset_uri, str):
        return fail("VALIDATION_ERROR", "dataset_uri is required and must be a string")

    allowlist = _allowlist_prefixes()
    if allowlist and not validate_uri_allowlist(dataset_uri, allowlist):
        return fail("VALIDATION_ERROR", f"dataset_uri is not in allowlist: {allowlist}")

    model_type = payload.get("model_type", "lightgbm")
    if model_type not in ("linear_regression", "lightgbm", "moving_average"):
        return fail("VALIDATION_ERROR", f"Unknown model_type: {model_type}")

    target = payload.get("target")
    if not target:
        return fail("VALIDATION_ERROR", "target is required")

    model_output_uri = payload.get("model_output_uri") or MODEL_OUTPUT_URI_PREFIX
    if allowlist and not validate_uri_allowlist(model_output_uri, allowlist):
        return fail("VALIDATION_ERROR", "model_output_uri is not in allowlist")

    # 2. Load dataset
    try:
        df = load_dataset(
            dataset_uri,
            required_columns={"date"},
            target_hint=target,
        )
    except ValueError as e:
        return fail("DATASET_LOAD_FAILED", str(e))
    except Exception as e:
        return fail("DATASET_LOAD_FAILED", f"Failed to load dataset: {e}")

    # 3. Prepare and fit
    try:
        model_obj, metrics_history = prepare_and_fit(
            df,
            model_type=model_type,
            target=target,
            features=payload.get("features", []),
            params=payload.get("params", {}),
            loss=payload.get("loss", "mse"),
            metrics_requested=payload.get("metrics", ["mse", "mae"]),
            forecast_horizon=max(1, int(payload.get("forecast_horizon", 1))),
            calendar_features=payload.get("calendar_features") or [],
            future_features=payload.get("future_features") or [],
            random_state=42,
        )
    except (ValueError, RuntimeError) as e:
        return fail("TRAINING_FAILED", str(e))
    except Exception as e:
        return fail("TRAINING_FAILED", f"Training error: {e}")

    # 4. Save artifact
    final = metrics_history[-1] if metrics_history else {}
    meta = {
        "model_type": model_type,
        "target": target,
        "features": payload.get("features", []),
        "params": payload.get("params", {}),
        "train_metrics": final.get("train"),
        "val_metrics": final.get("val"),
        "created_at": datetime.utcnow().isoformat() + "Z",
        "task_id": task_id,
        "dataset_uri": dataset_uri.split("?")[0],
    }
    try:
        model_uri = _save_model_artifact(model_obj, meta, model_output_uri, task_id)
    except Exception as e:
        return fail("UPLOAD_FAILED", f"Failed to save model: {e}")

    return {
        "ok": True,
        "task_id": task_id,
        "model_uri": model_uri,
        "metrics": final,
        "metrics_history": metrics_history,
        "duration_sec": round(time.time() - started, 2),
    }
