"""
Load dataset from a URI (s3://, file://) via fsspec.
Validates required columns and basic dtypes.
"""

from typing import List, Optional, Set

import pandas as pd


def _get_fsspec():
    try:
        import fsspec
        return fsspec
    except ImportError as e:
        raise RuntimeError(
            "fsspec is required for dataset_uri. Install with: pip install fsspec"
        ) from e


def load_dataset(
    uri: str,
    required_columns: Optional[Set[str]] = None,
    date_col: str = "date",
    target_hint: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load a DataFrame from uri (s3://..., file://..., or local path).
    Supports .parquet and .csv. Validates presence of required_columns
    and that date_col exists if required_columns contains it.
    """
    fsspec = _get_fsspec()
    required_columns = required_columns or set()

    if uri.lower().endswith(".parquet"):
        with fsspec.open(uri, "rb") as f:
            df = pd.read_parquet(f)
    elif uri.lower().endswith(".csv"):
        with fsspec.open(uri, "rb") as f:
            df = pd.read_csv(f)
    else:
        # try parquet first, then csv
        try:
            with fsspec.open(uri, "rb") as f:
                df = pd.read_parquet(f)
        except Exception:
            with fsspec.open(uri, "rb") as f:
                df = pd.read_csv(f)

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Dataset at {uri} missing required columns: {sorted(missing)}")

    if date_col in required_columns and date_col in df.columns:
        try:
            pd.to_datetime(df[date_col])
        except Exception as e:
            raise ValueError(f"Column '{date_col}' is not parseable as date: {e}") from e

    if target_hint and target_hint in df.columns and not pd.api.types.is_numeric_dtype(df[target_hint]):
        raise ValueError(f"Target column '{target_hint}' must be numeric")

    return df


def validate_uri_allowlist(uri: str, allowed_prefixes: List[str]) -> bool:
    """Return True if uri starts with one of allowed_prefixes (e.g. s3://bucket/, file:///data/)."""
    if not allowed_prefixes:
        return True
    uri_clean = uri.split("?")[0]
    for p in allowed_prefixes:
        pre = p.rstrip("/")
        if uri_clean == pre or uri_clean.startswith(pre + "/"):
            return True
    return False
