"""
Training utilities: dataset preparation, metrics, and model fitting.

Used by both the in-process API (factor_constructor_server) and
the Celery worker for async training jobs.
"""

from .calendar import add_calendar_features, expand_for_horizons, build_calendar_features_map
from .metrics import compute_ml_metrics
from .fit import prepare_and_fit
from .dataset_uri import load_dataset, validate_uri_allowlist

__all__ = [
    "add_calendar_features",
    "expand_for_horizons",
    "build_calendar_features_map",
    "compute_ml_metrics",
    "prepare_and_fit",
    "load_dataset",
    "validate_uri_allowlist",
]
