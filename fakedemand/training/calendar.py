"""Calendar features and horizon expansion for time-series training."""

from typing import List, Optional

import pandas as pd


def build_calendar_features_map():
    return {
        "day_of_week": lambda d: d.dt.dayofweek.astype(int),
        "day_of_month": lambda d: d.dt.day.astype(int),
        "month": lambda d: d.dt.month.astype(int),
        "week_of_year": lambda d: d.dt.isocalendar().week.astype(int),
        "quarter": lambda d: d.dt.quarter.astype(int),
        "is_weekend": lambda d: (d.dt.dayofweek >= 5).astype(int),
        "year": lambda d: d.dt.year.astype(int),
    }


def add_calendar_features(
    df: pd.DataFrame,
    features: List[str],
    date_col: str = "date",
) -> pd.DataFrame:
    """Add calendar-derived columns. Modifies copy of df if needed."""
    if not features or date_col not in df.columns:
        return df
    cmap = build_calendar_features_map()
    dates = pd.to_datetime(df[date_col])
    for feat in features:
        if feat in cmap:
            df = df.copy()
            df[feat] = cmap[feat](dates)
    return df


def expand_for_horizons(
    df: pd.DataFrame,
    target: str,
    horizon: int,
    future_features: Optional[List[str]] = None,
    date_col: str = "date",
) -> pd.DataFrame:
    """
    Multi-step expansion: for each row at time t, create N copies with
    horizon 1..N and target = target[t+h]. future_features are shifted
    accordingly. Rows where shifted target is NaN are dropped.
    """
    if horizon <= 1:
        out = df.copy()
        out["horizon"] = 1
        return out
    future_features = [f for f in (future_features or []) if f in df.columns and f != target]
    entity_cols = [
        c
        for c in df.columns
        if c not in (date_col, target, "__split__")
        and (c.endswith("_id") or "_level_" in c or c == "id")
    ]
    parts = []
    for h in range(1, horizon + 1):
        part = df.copy()
        part["horizon"] = h
        if entity_cols and date_col in df.columns:
            part = part.sort_values(entity_cols + [date_col])
            part[target] = part.groupby(entity_cols)[target].shift(-h)
            for feat in future_features:
                part[feat] = part.groupby(entity_cols)[feat].shift(-h)
        else:
            if date_col in df.columns:
                part = part.sort_values(date_col)
            part[target] = part[target].shift(-h)
            for feat in future_features:
                part[feat] = part[feat].shift(-h)
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    result = result.dropna(subset=[target]).reset_index(drop=True)
    return result
