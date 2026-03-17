"""Regression metrics for training and validation."""

from typing import Any, Dict, List, Union

import numpy as np


def compute_ml_metrics(
    y_true: Union[List, np.ndarray],
    y_pred: Union[List, np.ndarray],
    metric_names: List[str],
) -> Dict[str, Any]:
    """Compute requested metrics; returns dict with metric name -> value (or None)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if len(yt) == 0:
        return {m: None for m in metric_names}
    out = {}
    for m in metric_names:
        if m == "mse":
            out[m] = round(float(np.mean((yt - yp) ** 2)), 6)
        elif m == "rmse":
            out[m] = round(float(np.sqrt(np.mean((yt - yp) ** 2))), 6)
        elif m == "mae":
            out[m] = round(float(np.mean(np.abs(yt - yp))), 6)
        elif m == "r2":
            ss_res = float(np.sum((yt - yp) ** 2))
            ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
            out[m] = round(1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0, 6)
        elif m == "mape":
            nz = yt != 0
            out[m] = (
                round(float(np.mean(np.abs((yt[nz] - yp[nz]) / yt[nz])) * 100), 4)
                if nz.any()
                else None
            )
        else:
            out[m] = None
    return out
