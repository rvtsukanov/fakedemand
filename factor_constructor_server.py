#!/usr/bin/env python3
"""
Backend for the Factor Constructor web app.

Serves:
- GET /api/factors — list of factor types with __init__ parameter schemas
- POST /api/compute — compute a single row with given factor chain; returns dates + series to plot

Run: python factor_constructor_server.py
Then open factor_constructor.html in a browser (or serve it from the same origin).
"""

import collections
import inspect
import json
import datetime
import os
import sqlite3
import sys
import threading
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from flask import Flask, request, jsonify, send_from_directory, Response
    from flask_cors import CORS
except ImportError as e:
    exe = sys.executable
    print(
        f"Flask not found. This Python: {exe}\n"
        f"Install into this env:  {exe} -m pip install -r requirements-constructor.txt",
        file=sys.stderr,
    )
    raise SystemExit(1) from e

import pandas as pd
import numpy as np

# Import after we may have changed into project directory
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB_PATH = ROOT / "factor_state.db"

from fakedemand.series import Row
from fakedemand.training import (
    add_calendar_features as _add_calendar_features,
    expand_for_horizons as _expand_for_horizons,
    build_calendar_features_map as _build_calendar_features_map,
    prepare_and_fit,
    validate_uri_allowlist as _validate_uri_allowlist,
)
try:
    from fakedemand.tasks.train import celery_app as _celery_app, train_model_task as _train_model_task
    _CELERY_OK = True
except ImportError:
    _celery_app = None
    _train_model_task = None
    _CELERY_OK = False
from fakedemand.factors import (
    OOS,
    LinearTrend,
    ChangePoints,
    Seasonality,
    NewTrend,
    Sales,
    Constant,
    Multiplier,
    Promo,
    Noise,
    Elasticity,
    RandomZero,
    Mock,
)

# All factor classes exposed to the constructor (order = display order in bank)
FACTOR_CLASSES = [
    Constant,
    Multiplier,
    Sales,
    LinearTrend,
    ChangePoints,
    Seasonality,
    NewTrend,
    OOS,
    Promo,
    RandomZero,
    Elasticity,
    Noise,
    Mock,
]

# Map class -> registry id (stable name for frontend)
FACTOR_CLASS_TO_ID = {c: (getattr(c, "name", None) or c.__name__).lower() for c in FACTOR_CLASSES}
FACTOR_ID_TO_CLASS = {v: c for c, v in FACTOR_CLASS_TO_ID.items()}


def _get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db() -> None:
    conn = _get_db_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS workspaces (
                id TEXT PRIMARY KEY,
                state TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def _default_params_for_factor(factor_class: type) -> Dict[str, Any]:
    """Sensible defaults for a factor so we can instantiate it without user input."""
    defaults = {
        "constant": {"value": 1.0},
        "multiplier": {"value": 1.0},
        "sales": {"level": 100.0, "scale": 15.0},
        "oos": {"proba_oos": 0.1, "precision": 2},
        "changepoints": {"num_change_points": 3, "min_level": 0.5, "max_level": 2.0},
        "seasonality": {"peaks": ["july"], "amplitude": 0.2, "phase_shift": 0.0},
        "newtrend": {"delta": 0.2},
        "promo": {"promo_value": 2.0, "num_random_promos": 3, "min_promo_length": 2, "max_promo_length": 5},
        "random_zero": {"num_random_zero_periods": 2, "min_zero_length": 2, "max_zero_length": 5, "non_zero_value": 1.0},
        "elasticity": {"pow": 0.4, "shift": 2.0},
        "noise": {"noise_level": 0.1, "noise_type": "normal"},
        "trend": {"descend": False, "delta": 0.5},
        "mock": {},
    }
    fid = FACTOR_CLASS_TO_ID.get(factor_class)
    return defaults.get(fid, {})


def _param_schema_from_class(factor_class: type) -> List[Dict[str, Any]]:
    """Build a list of parameter definitions from factor __init__ (excluding self)."""
    sig = inspect.signature(factor_class.__init__)
    default_params = _default_params_for_factor(factor_class)
    params = []
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        default = param.default if param.default is not inspect.Parameter.empty else None
        if default is None and name in default_params:
            default = default_params[name]
        annotation = param.annotation if param.annotation is not inspect.Parameter.empty else None
        kind = "optional" if default is not None else "required"
        if annotation is not None:
            type_str = getattr(annotation, "__name__", str(annotation))
        else:
            type_str = "any"
        params.append({
            "name": name,
            "default": default,
            "kind": kind,
            "type": type_str,
        })
    return params


def build_factors_registry() -> List[Dict[str, Any]]:
    """Return list of factor definitions for the frontend."""
    out = []
    for cls in FACTOR_CLASSES:
        fid = FACTOR_CLASS_TO_ID[cls]
        name = getattr(cls, "name", cls.__name__)
        params = _param_schema_from_class(cls)
        out.append({
            "id": fid,
            "name": name,
            "displayName": name.replace("_", " ").title(),
            "params": params,
        })
    return out


def _coerce_param(value: Any, default: Any, type_str: str = "") -> Any:
    """Coerce JSON/form value to a type suitable for factor __init__. Never pass strings to numeric params."""
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return default

    if isinstance(default, bool):
        return bool(value) if isinstance(value, bool) else str(value).lower() in ("true", "1", "yes")
    if isinstance(default, int) and not isinstance(default, bool):
        try:
            return int(float(value)) if isinstance(value, str) else int(value)
        except (TypeError, ValueError):
            return default
    if isinstance(default, float):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default
    if isinstance(default, list):
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return [v.strip() for v in value.split(",") if v.strip()]
        return default or []

    # Optional[int], Optional[float], or param with default None: coerce string to number when possible
    if default is None and isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            if "int" in type_str or s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
                return int(float(s))
            return float(s)
        except (TypeError, ValueError):
            return None
    if isinstance(value, str) and ("int" in type_str or "float" in type_str):
        try:
            if "int" in type_str:
                return int(float(value))
            return float(value)
        except (TypeError, ValueError):
            return default
    return value


def compute_series(
    factors_spec: List[Dict[str, Any]],
    date_left: str = "2022-01-01",
    date_right: str = "2023-01-01",
    date_freq: str = "W-MON",
) -> Dict[str, Any]:
    """
    Build a Row from factor chain and return dates + series for the last factor (the "output").
    factors_spec: [ {"id": "sales", "params": {"level": 100, "scale": 20}}, ... ]
    """
    date_left_d = datetime.date.fromisoformat(date_left)
    date_right_d = datetime.date.fromisoformat(date_right)

    factors = []
    for spec in factors_spec:
        fid = spec.get("id")
        if fid not in FACTOR_ID_TO_CLASS:
            return {"error": f"Unknown factor id: {fid}"}
        cls = FACTOR_ID_TO_CLASS[fid]
        param_schema = _param_schema_from_class(cls)
        params = {}
        for p in param_schema:
            key = p["name"]
            default = p["default"]
            type_str = p.get("type", "")
            raw = spec.get("params", {}).get(key)
            params[key] = _coerce_param(raw, default, type_str)
        try:
            factor = cls(**params)
            factors.append(factor)
        except Exception as e:
            return {"error": f"Failed to create {fid}: {e}"}

    if not factors:
        return {"error": "At least one factor is required"}

    try:
        row = Row(
            idx=0,
            factors=factors,
            date_left=date_left_d,
            date_right=date_right_d,
            date_freq=date_freq,
        )
        df = row.get_pandas_df()
    except Exception as e:
        return {"error": str(e)}

    # Output series = last factor's processed values (column name = last factor's name)
    last_factor = row.factors[-1]
    column_name = last_factor.name
    if column_name not in df.columns:
        column_name = df.columns[-1]

    dates = [d.isoformat() for d in df["date"]]
    series = df[column_name].tolist()
    # Optional: return all factor columns for debugging
    columns = {col: df[col].tolist() for col in df.columns if col not in ("date", "id")}

    return {
        "dates": dates,
        "series": series,
        "column_name": column_name,
        "columns": columns,
    }


# ---------- Export: hierarchy objects -> Row per object, groups -> GroupFactorConfig-like chains ----------

def _hier_normalize_weights(nodes: List[Dict]) -> List[float]:
    """Normalize weights of sibling nodes to sum to 1."""
    if not nodes:
        return []
    total = sum(float(n.get("weight") or 0) for n in nodes)
    if total <= 0:
        return [1.0 / len(nodes)] * len(nodes)
    return [float(n.get("weight") or 0) / total for n in nodes]


def _hier_collect_leaves_with_share(nodes: List[Dict], parent_norm_weight: float) -> List[Tuple[Dict, float]]:
    """Recursively collect leaves with their share of parent weight (depth-first order)."""
    if not nodes:
        return []
    norms = _hier_normalize_weights(nodes)
    out = []
    for i, node in enumerate(nodes):
        w = parent_norm_weight * norms[i]
        children = node.get("children") or node.get("tree") or []
        if not children:
            out.append((node, w))
        else:
            out.extend(_hier_collect_leaves_with_share(children, w))
    return out


def _hier_assign_counts_to_leaves(children: List[Dict], N: int) -> List[Tuple[str, int]]:
    """
    Distribute N across leaves by weight. Returns list of (leaf_node_id, count) in depth-first order.
    Modifies nodes in place with _count for display; we return the ordered list for row index -> node mapping.
    """
    leaves = _hier_collect_leaves_with_share(children, 1.0)
    if not leaves:
        return []
    total_share = sum(l[1] for l in leaves)
    scale = 1.0 / total_share if total_share > 0 else 0
    exact = [(l[1] * scale) * N for l in leaves]
    counts = [int(x) for x in exact]
    remainder = N - sum(counts)
    frac = sorted(enumerate(x - c for x, c in zip(exact, counts)), key=lambda t: -t[1])
    for r in range(remainder):
        counts[frac[r][0]] += 1
    for (node, _), c in zip(leaves, counts):
        node["_count"] = c
    return [(node.get("id", ""), c) for (node, _), c in zip(leaves, counts)]


def _hier_node_descendants(node: Dict) -> set:
    """Return set of node id and all descendant ids."""
    out = {node.get("id")}
    for ch in (node.get("children") or node.get("tree") or []):
        out |= _hier_node_descendants(ch)
    return out


def _hier_find_node_by_id(nodes: List[Dict], nid: str) -> Optional[Dict]:
    for n in nodes:
        if n.get("id") == nid:
            return n
        found = _hier_find_node_by_id(n.get("children") or n.get("tree") or [], nid)
        if found:
            return found
    return None


def _hier_path_to_node(nodes: List[Dict], target_id: str, path: Optional[List[str]] = None) -> Optional[List[str]]:
    """Find path from root to node with target_id. Returns list of node names (text values)."""
    if path is None:
        path = []
    for n in nodes:
        name = str(n.get("name") or "").strip()
        if n.get("id") == target_id:
            return path + [name]
        children = n.get("children") or n.get("tree") or []
        found = _hier_path_to_node(children, target_id, path + [name])
        if found:
            return found
    return None


def _hier_name_to_prefix(name: str) -> str:
    """Convert hierarchy name to safe column prefix: lowercase, alphanumeric + underscore."""
    if not name:
        return "hierarchy"
    s = "".join(c if c.isalnum() or c in " _-" else "" for c in str(name).strip())
    return s.replace(" ", "_").replace("-", "_").lower() or "hierarchy"


def _build_hierarchy_axis(hier: Dict) -> Tuple[int, List[str], Dict[str, set], List[str]]:
    """
    Build axis for one hierarchy: total N, index -> leaf node_id list, node_id -> descendants set,
    ordered_leaf_ids (unique leaves in depth-first order, for human-readable export ids).
    hier: { id, name, n, tree: [ { id, name, weight, children: [] } ] }
    When n is not set or 0: use N = num_leaves so all leaves are represented (fixes "only first region" bug).
    """
    tree = hier.get("tree") or hier.get("children") or []
    raw_n = hier.get("n")
    N = int(raw_n) if raw_n is not None and str(raw_n).strip() != "" else 0
    leaves = _hier_collect_leaves_with_share(tree, 1.0)
    num_leaves = len(leaves)
    if N <= 0:
        N = max(1, num_leaves)  # All leaves represented when n not set
    ordered_leaves = _hier_assign_counts_to_leaves(tree, N)  # [(node_id, count), ...]
    ordered_leaf_ids = [nid for nid, _ in ordered_leaves]
    index_to_node_id = []
    for nid, cnt in ordered_leaves:
        index_to_node_id.extend([nid] * cnt)
    # Build node_id -> descendants (including self) for all nodes in tree
    def collect_all_nodes(nodes: List[Dict]) -> List[Dict]:
        out = []
        for n in nodes:
            out.append(n)
            out.extend(collect_all_nodes(n.get("children") or n.get("tree") or []))
        return out
    all_nodes = collect_all_nodes(tree)
    node_to_descendants = {}
    for n in all_nodes:
        node_to_descendants[n.get("id", "")] = _hier_node_descendants(n)
    return N, index_to_node_id, node_to_descendants, ordered_leaf_ids


def _total_rows_and_row_to_nodes(state_hier: Optional[Dict]) -> Tuple[int, List[Dict[str, str]]]:
    """
    state_hier: { hierarchies: [ { id, name, n, tree } ], globalTotalRows?, proportion? }
    Returns (total_rows, row_index -> list of { hier_id, node_id } for each dimension).
    """
    if not state_hier or not state_hier.get("hierarchies"):
        return 1, [{}]
    hierarchies = state_hier["hierarchies"]
    axes = []
    for h in hierarchies:
        N, index_to_node, _, _ = _build_hierarchy_axis(h)
        axes.append((h["id"], N, index_to_node))
    if not axes:
        return 1, [{}]
    total = 1
    for _, N, _ in axes:
        total *= N
    # Row index i -> (i0, i1, ...) where i = i0 + i1*N0 + i2*N0*N1 + ...
    strides = []
    s = 1
    for _, N, _ in axes:
        strides.append(s)
        s *= N
    row_to_nodes = []
    for i in range(total):
        node_ids = {}
        for idx, (hier_id, N, index_to_node) in enumerate(axes):
            stride = strides[idx]
            dim_index = (i // stride) % N
            node_ids[hier_id] = index_to_node[dim_index] if dim_index < len(index_to_node) else ""
        row_to_nodes.append(node_ids)
    return total, row_to_nodes


def _group_hier_nodes(g: Dict, hierarchy_ids: List[str]) -> Dict[str, Optional[str]]:
    """
    Build per-dimension node filter for a group. Returns { hier_id: node_id or None }.
    None = "all" for that dimension (no filter). Supports:
    - hierNodes: { "h1": "n_x", "h2": null } (one entry per key; null = all)
    - legacy hierId/nodeId: single dimension filter, others = all.
    """
    out: Dict[str, Optional[str]] = {}
    hn = g.get("hierNodes") or g.get("hier_nodes")
    if isinstance(hn, dict):
        for hid in hierarchy_ids:
            out[hid] = hn.get(hid) if hn.get(hid) else None
    else:
        # Legacy: single hierId/nodeId
        leg_hid = g.get("hierId") or g.get("hier_id")
        leg_nid = g.get("nodeId") or g.get("node_id")
        for hid in hierarchy_ids:
            out[hid] = leg_nid if (leg_hid == hid and leg_nid) else None
    return out


def _groups_apply_to_row(
    row_nodes_by_hier: Dict[str, str],
    standard_group: Dict,
    groups_list: List[Dict],
    hier_axes: List[Tuple[str, Dict[str, set]]],
    hierarchy_ids: List[str],
) -> List[int]:
    """
    Return list of group indices that apply to this row. 0 = standard, 1.. = groups_list index.
    hier_axes: per hierarchy (hier_id, node_to_descendants).
    hierarchy_ids: list of hier ids (one per primary key / tab).
    Group applies when for each dimension: if group specifies a node, row's node must be that node or descendant; if "all" (null), any row matches.
    """
    applicable = [0]  # standard always applies
    for g_idx, g in enumerate(groups_list):
        hier_nodes = _group_hier_nodes(g, hierarchy_ids)
        matches = True
        for hier_id, filter_node_id in hier_nodes.items():
            if filter_node_id is None or filter_node_id == "":
                continue  # "all" for this dimension
            row_node = row_nodes_by_hier.get(hier_id)
            if not row_node:
                matches = False
                break
            node_to_desc = None
            for hid, nd in hier_axes:
                if hid == hier_id:
                    node_to_desc = nd
                    break
            if not node_to_desc:
                matches = False
                break
            descendants = node_to_desc.get(filter_node_id, set())
            if row_node not in descendants:
                matches = False
                break
        if matches:
            applicable.append(g_idx + 1)
    return applicable


SALES_FACTOR_ID = "sales"


def _normalize_merged_chain(chain: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate Sales factor and ensure it is always last in the chain."""
    non_sales = []
    sales_blocks = []
    for block in chain:
        fid = block.get("id")
        if fid == SALES_FACTOR_ID:
            sales_blocks.append(block)
        else:
            non_sales.append(block)
    if sales_blocks:
        return non_sales + [sales_blocks[-1]]  # last Sales wins
    return non_sales


def _scenario_to_factor_chain(
    scenario: Dict,
    param_overrides: Optional[Dict] = None,
) -> List[Dict[str, Any]]:
    """Convert scenario pipeline to list of { id, params } for compute_series. param_overrides: optional { factorId: { paramName: value } }."""
    pipeline = scenario.get("pipeline") or []
    chain = []
    overrides = param_overrides or {}
    for block in pipeline:
        fid = block.get("id")
        if not fid or fid not in FACTOR_ID_TO_CLASS:
            continue
        params = dict(block.get("params") or {})
        if fid in overrides:
            for k, v in (overrides[fid] or {}).items():
                if v is not None:
                    params[k] = v
        chain.append({"id": fid, "params": params})
    return chain


def _build_merged_factors_spec_for_row(
    row_index: int,
    row_nodes_by_hier: Dict[str, str],
    state_groups: Dict,
    state_factors: Dict,
    hier_axes: List[Tuple[str, Dict[str, set]]],
) -> List[Dict[str, Any]]:
    """
    Build factor chain for this row. Rows covered by any group use that group's factors only.
    Rows not covered by any group use the standard group. Standard is fallback, not additive.
    """
    standard = state_groups.get("standardGroup") or {}
    groups_list = state_groups.get("groups") or []
    scenarios = state_factors.get("scenarios") or []
    scenario_by_id = {s["id"]: s for s in scenarios if s.get("id")}

    hierarchy_ids = [hid for hid, _ in hier_axes]
    applicable = _groups_apply_to_row(row_nodes_by_hier, standard, groups_list, hier_axes, hierarchy_ids)
    merged = []
    group_indices = [gi for gi in applicable if gi > 0]

    if group_indices:
        # Row is covered by at least one group: use only group factors (standard is fallback for uncovered)
        for gi in group_indices:
            g = groups_list[gi - 1]
            sid = g.get("factorId") or g.get("factor_id")
            if not sid or sid not in scenario_by_id:
                continue
            overrides = _param_overrides_from_group(g)
            merged.extend(_scenario_to_factor_chain(scenario_by_id[sid], overrides))
    else:
        # Row not covered by any group: use standard group
        sid = standard.get("factorId") or standard.get("factor_id")
        if sid and sid in scenario_by_id:
            overrides = _param_overrides_from_group(standard)
            merged.extend(_scenario_to_factor_chain(scenario_by_id[sid], overrides))
    return _normalize_merged_chain(merged)


def _param_overrides_from_group(group: Dict) -> Optional[Dict[str, Dict[str, Any]]]:
    """Convert group paramDistributions/paramDistParams to per-factor param overrides. For now use current values from paramDistParams if present."""
    param_dist = group.get("paramDistributions") or {}
    param_params = group.get("paramDistParams") or {}
    if not param_dist and not param_params:
        return None
    # paramDistributions: { factorId: { paramName: distId } }
    # paramDistParams: { factorId: { paramName: { distParam: value } } }
    # We don't sample here; we use fixed values from paramDistParams (e.g. mean) for export. Full sampling would use distId.
    overrides = {}
    for factor_id, per_param in (param_params or {}).items():
        if not isinstance(per_param, dict):
            continue
        overrides[factor_id] = {}
        for param_name, dist_params in per_param.items():
            if isinstance(dist_params, dict) and "mean" in dist_params:
                overrides[factor_id][param_name] = dist_params["mean"]
            elif isinstance(dist_params, dict) and "low" in dist_params and "high" in dist_params:
                overrides[factor_id][param_name] = (dist_params["low"] + dist_params["high"]) / 2
    return overrides if overrides else None


def _get_date_range(state_factors: Dict) -> Tuple[str, str, str]:
    date_left = "2022-01-01"
    date_right = "2023-01-01"
    date_freq = "W-MON"
    factors = state_factors.get("factors") or state_factors
    if factors.get("dateLeft"):
        date_left = factors["dateLeft"]
    if factors.get("dateRight"):
        date_right = factors["dateRight"]
    if factors.get("dateFreq"):
        date_freq = factors["dateFreq"]
    return date_left, date_right, date_freq


def _num_dates(date_left: str, date_right: str, date_freq: str) -> int:
    """Number of date points in the range (same logic as Row.date_range)."""
    dr = pd.date_range(date_left, date_right, freq=date_freq)
    return len(dr)


def export_stats(state: Dict) -> Dict[str, Any]:
    """Return total_pk_pairs, total_rows (final table = pk_pairs × num_dates), num_dates, group_summary."""
    state_hier = state.get("hier") or state.get("hierarchies")
    state_groups = state.get("groups") or {}
    state_factors = state.get("factors") or {}
    total_pk_pairs, row_to_nodes = _total_rows_and_row_to_nodes(state_hier)
    date_left, date_right, date_freq = _get_date_range(state_factors)
    num_dates = _num_dates(date_left, date_right, date_freq)
    total_rows = total_pk_pairs * num_dates  # rows in final flat table
    hierarchies = (state_hier or {}).get("hierarchies") or []
    hier_axes = []
    for h in hierarchies:
        _, _, node_to_desc, _ = _build_hierarchy_axis(h)
        hier_axes.append((h["id"], node_to_desc))
    standard = state_groups.get("standardGroup") or {}
    groups_list = state_groups.get("groups") or []
    group_names = ["Standard (uncovered)"] + [g.get("name") or f"Group {i+1}" for i, g in enumerate(groups_list)]
    group_row_counts = [0] * len(group_names)
    for row_nodes in row_to_nodes:
        hierarchy_ids = [h["id"] for h in hierarchies]
        applicable = _groups_apply_to_row(row_nodes, standard, groups_list, hier_axes, hierarchy_ids)
        group_indices = [gi for gi in applicable if gi > 0]
        if group_indices:
            for gi in group_indices:
                if gi < len(group_row_counts):
                    group_row_counts[gi] += 1
        else:
            group_row_counts[0] += 1  # Standard only for uncovered rows
    scenarios = state_factors.get("scenarios") or []
    scenario_by_id = {s["id"]: s for s in scenarios if s.get("id")}

    def factor_names_for_group(g: Dict) -> List[str]:
        sid = g.get("factorId") or g.get("factor_id")
        if not sid or sid not in scenario_by_id:
            return []
        pipeline = scenario_by_id[sid].get("pipeline") or []
        return [b.get("id") or "" for b in pipeline if b.get("id")]

    summary = []
    for i, name in enumerate(group_names):
        g = standard if i == 0 else (groups_list[i - 1] if i <= len(groups_list) else {})
        factors_list = factor_names_for_group(g)
        summary.append({
            "name": name,
            "factors": factors_list,
            "row_count": group_row_counts[i] if i < len(group_row_counts) else 0,
        })
    return {
        "total_pk_pairs": total_pk_pairs,
        "total_rows": total_rows,
        "num_dates": num_dates,
        "group_summary": summary,
    }


def _build_full_dataframe(
    state: Dict,
    max_rows: Optional[int] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Build flat table: one row per hierarchy object, columns = date, id, {name}_level_k (text path), factor outputs. Returns (df, error)."""
    state_hier = state.get("hier") or state.get("hierarchies")
    state_groups = state.get("groups") or {}
    state_factors = state.get("factors") or {}
    date_left, date_right, date_freq = _get_date_range(state_factors)
    total_rows, row_to_nodes = _total_rows_and_row_to_nodes(state_hier)
    hierarchies = (state_hier or {}).get("hierarchies") or []
    hier_axes = []
    hier_display_id: Dict[str, Dict[str, str]] = {}  # hier_id -> node_id -> "product_1", "store_1", ...
    for idx, h in enumerate(hierarchies):
        _, _, node_to_desc, ordered_leaf_ids = _build_hierarchy_axis(h)
        hier_axes.append((h["id"], node_to_desc))
        prefix = _hier_name_to_prefix(h.get("name") or "")
        if prefix == "hierarchy":
            prefix = f"hierarchy_{idx}"
        hier_id = h.get("id") or f"h{idx}"
        hier_display_id[hier_id] = {nid: f"{prefix}_{i + 1}" for i, nid in enumerate(ordered_leaf_ids)}

    if max_rows is not None:
        total_rows = min(total_rows, max_rows)

    all_dfs = []
    for row_index in range(total_rows):
        row_nodes = row_to_nodes[row_index]
        factors_spec = _build_merged_factors_spec_for_row(
            row_index, row_nodes, state_groups, state_factors, hier_axes,
        )
        if not factors_spec:
            continue
        result = compute_series(factors_spec, date_left, date_right, date_freq)
        if "error" in result:
            return None, result["error"]
        # result: dates, series, column_name, columns (dict of col -> list)
        df_one = pd.DataFrame({"date": result["dates"], "id": [row_index] * len(result["dates"])})
        for col, values in (result.get("columns") or {}).items():
            df_one[col] = values
        if result.get("column_name") and result["column_name"] not in df_one.columns:
            df_one[result["column_name"]] = result["series"]
        for idx, h in enumerate(hierarchies):
            hier_id = h.get("id") or f"h{idx}"
            prefix = _hier_name_to_prefix(h.get("name") or "")
            if prefix == "hierarchy":
                prefix = f"hierarchy_{idx}"
            node_id = row_nodes.get(hier_id) or ""
            # Human-readable key ID column (e.g. product_1, store_1) from hierarchy name
            display_id = hier_display_id.get(hier_id, {}).get(node_id, node_id)
            df_one[f"{prefix}_id"] = display_id
            tree = h.get("tree") or h.get("children") or []
            path = _hier_path_to_node(tree, node_id) if node_id else []
            for k, name in enumerate(path, 1):
                df_one[f"{prefix}_level_{k}"] = name
        all_dfs.append(df_one)
    if not all_dfs:
        return None, "No rows generated (add factors to standard group or groups)"
    df = pd.concat(all_dfs, ignore_index=True)
    # Fill NaN in numeric output columns (OOS/zeros are valid 0s; NaN from edge cases -> 0)
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    for c in numeric_cols:
        if c != "id":  # keep id as-is
            df[c] = df[c].fillna(0)
    return df, None


def export_preview(state: Dict, max_preview_rows: int = 5) -> Dict[str, Any]:
    """Return stats + small preview table (first max_preview_rows hierarchy objects, each with full date range)."""
    stats = export_stats(state)
    df, err = _build_full_dataframe(state, max_rows=max_preview_rows)
    if err:
        stats["error"] = err
        stats["preview_rows"] = []
        return stats
    # Limit preview: first max_preview_rows objects, all date points per object
    if len(df) > 0:
        preview_ids = df["id"].unique()[:max_preview_rows]
        preview_df = df[df["id"].isin(preview_ids)]
    else:
        preview_df = df
    stats["preview_rows"] = preview_df.to_dict(orient="records") if not preview_df.empty else []
    stats["preview_columns"] = list(preview_df.columns) if not preview_df.empty else []
    return stats


def export_full_data(state: Dict) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    return _build_full_dataframe(state, max_rows=None)


app = Flask(__name__, static_folder=".")
CORS(app)

FACTORS_REGISTRY = build_factors_registry()
_init_db()


@app.route("/api/factors")
def api_factors():
    return jsonify(FACTORS_REGISTRY)


@app.route("/api/num_dates")
def api_num_dates():
    """Return number of date points for given range. Query params: date_left, date_right, date_freq."""
    date_left = request.args.get("date_left", "2022-01-01")
    date_right = request.args.get("date_right", "2023-01-01")
    date_freq = request.args.get("date_freq", "W-MON")
    try:
        n = _num_dates(date_left, date_right, date_freq)
        return jsonify({"num_dates": n})
    except Exception as e:
        return jsonify({"error": str(e), "num_dates": 0}), 400


@app.route("/api/compute", methods=["POST"])
def api_compute():
    data = request.get_json() or {}
    factors_spec = data.get("factors", [])
    date_left = data.get("date_left", "2022-01-01")
    date_right = data.get("date_right", "2023-01-01")
    date_freq = data.get("date_freq", "W-MON")
    result = compute_series(factors_spec, date_left, date_right, date_freq)
    return jsonify(result)


def _get_state_json(workspace_id: str) -> Optional[Dict[str, Any]]:
    """Load workspace state from DB and return as dict, or None if missing/invalid."""
    conn = _get_db_connection()
    try:
        cur = conn.execute("SELECT state FROM workspaces WHERE id = ?", (workspace_id,))
        row = cur.fetchone()
    finally:
        conn.close()
    if not row:
        return None
    try:
        return json.loads(row["state"])
    except Exception:
        return None


@app.route("/api/state/<workspace_id>", methods=["GET", "HEAD"])
def api_get_state(workspace_id: str):
    state = _get_state_json(workspace_id)
    return jsonify({"state": state})


@app.route("/api/state/<workspace_id>", methods=["POST", "PUT"])
def api_save_state(workspace_id: str):
    data = request.get_json() or {}
    try:
        state_json = json.dumps(data)
    except TypeError as e:
        return jsonify({"error": f"State is not JSON-serializable: {e}"}), 400

    conn = _get_db_connection()
    try:
        # REPLACE works as an upsert for PRIMARY KEY in SQLite
        conn.execute(
            "REPLACE INTO workspaces (id, state, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP)",
            (workspace_id, state_json),
        )
        conn.commit()
    finally:
        conn.close()

    return jsonify({"ok": True})


@app.route("/api/workspace/<workspace_id>/state", methods=["GET"])
def api_workspace_state_json(workspace_id: str):
    """Return the current application state for the workspace as JSON (raw state object)."""
    state = _get_state_json(workspace_id)
    if state is None:
        return jsonify({})
    return jsonify(state)


def _build_state_json_schema() -> Dict[str, Any]:
    """Build JSON Schema that describes the application state structure."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "factor-constructor-state",
        "title": "Factor Constructor Application State",
        "type": "object",
        "description": "Full state of the Factor Constructor app: factors, hierarchy, groups.",
        "properties": {
            "factors": {
                "type": "object",
                "description": "Factors tab: scenarios and date range",
                "properties": {
                    "scenarios": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "name": {"type": "string"},
                                "description": {"type": "string"},
                                "pipeline": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "id": {"type": "string", "description": "Factor type id"},
                                            "params": {"type": "object", "additionalProperties": True},
                                        },
                                    },
                                },
                            },
                        },
                    },
                    "dateLeft": {"type": "string", "description": "Start date (ISO or YYYY-MM-DD)"},
                    "dateRight": {"type": "string", "description": "End date"},
                    "dateFreq": {"type": "string", "description": "Pandas date frequency e.g. W-MON"},
                },
            },
            "hier": {
                "type": "object",
                "description": "Hierarchy tab: trees and global total",
                "properties": {
                    "globalTotalRows": {"type": ["integer", "null"]},
                    "proportion": {"type": ["number", "null"]},
                    "exportedAt": {"type": "string", "format": "date-time"},
                    "hierarchies": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "name": {"type": "string"},
                                "n": {"type": ["integer", "null"]},
                                "tree": {
                                    "type": "array",
                                    "items": {"$ref": "#/$defs/hierNode"},
                                },
                            },
                        },
                    },
                },
            },
            "groups": {
                "type": "object",
                "description": "Groups tab: standard group and custom groups",
                "properties": {
                    "standardGroup": {
                        "type": "object",
                        "properties": {
                            "factorId": {"type": ["string", "null"]},
                            "distributionId": {"type": ["string", "null"]},
                            "paramDistributions": {"type": "object", "additionalProperties": True},
                            "paramDistParams": {"type": "object", "additionalProperties": True},
                        },
                    },
                    "groups": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "name": {"type": "string"},
                                "description": {"type": "string"},
                                "factorId": {"type": ["string", "null"]},
                                "hierNodes": {"type": "object", "additionalProperties": True},
                                "distributionId": {"type": ["string", "null"]},
                                "paramDistributions": {"type": "object", "additionalProperties": True},
                                "paramDistParams": {"type": "object", "additionalProperties": True},
                            },
                        },
                    },
                },
            },
        },
        "additionalProperties": True,
        "$defs": {
            "hierNode": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "weight": {"type": "number"},
                    "children": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/hierNode"},
                    },
                },
            },
        },
    }


@app.route("/api/state-schema", methods=["GET"])
def api_state_schema():
    """Return JSON Schema for the current application state structure."""
    return jsonify(_build_state_json_schema())


@app.route("/api/export/stats", methods=["POST"])
def api_export_stats():
    """Return total_rows and group_summary from current state."""
    data = request.get_json() or {}
    state = data.get("state") or data
    try:
        result = export_stats(state)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e), "total_pk_pairs": 0, "total_rows": 0, "num_dates": 0, "group_summary": []}), 400


@app.route("/api/export/preview", methods=["POST"])
def api_export_preview():
    """Return stats + preview table (few rows, few date points)."""
    data = request.get_json() or {}
    state = data.get("state") or data
    max_rows = min(int(data.get("max_preview_rows", 5)), 20)
    try:
        result = export_preview(state, max_preview_rows=max_rows)
        # Convert non-JSON-serializable types in preview_rows (NaN, inf, datetime)
        if result.get("preview_rows"):
            for r in result["preview_rows"]:
                for k, v in list(r.items()):
                    if hasattr(v, "isoformat"):
                        r[k] = v.isoformat() if v else None
                    elif pd.isna(v):
                        r[k] = None  # NaN, None, pd.NA are not valid JSON as NaN
                    else:
                        try:
                            f = float(v)
                            if f != f or abs(f) == float("inf"):
                                r[k] = None  # ±inf are not valid JSON
                        except (TypeError, ValueError):
                            pass
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e), "total_pk_pairs": 0, "total_rows": 0, "num_dates": 0, "group_summary": [], "preview_rows": [], "preview_columns": []}), 400


@app.route("/api/export/download", methods=["POST"])
def api_export_download():
    """Generate full flat table and return as CSV or XLSX."""
    data = request.get_json() or {}
    state = data.get("state") or data
    fmt = (data.get("format") or "csv").lower()
    if fmt not in ("csv", "xlsx"):
        fmt = "csv"
    df, err = export_full_data(state)
    if err or df is None:
        return jsonify({"error": err or "Failed to generate data"}), 400
    buf = BytesIO()
    if fmt == "xlsx":
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            return jsonify({"error": "XLSX export requires openpyxl. Install: pip install openpyxl"}), 500
        try:
            df.to_excel(buf, index=False, engine="openpyxl")
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        buf.seek(0)
        return Response(
            buf.getvalue(),
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": "attachment; filename=export.xlsx"},
        )
    else:
        buf.write(df.to_csv(index=False).encode("utf-8"))
        buf.seek(0)
        return Response(
            buf.getvalue(),
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=export.csv"},
        )


@app.route("/")
def index():
    return send_from_directory(str(ROOT), "factor_constructor.html")


def _load_state_schema_for_llm() -> str:
    """Load STATE_SCHEMA_LLM.md for LLM context."""
    path = ROOT / "STATE_SCHEMA_LLM.md"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def _generate_state_via_llm(prompt: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Call LLM to generate state JSON from user prompt. Returns (state_dict, error_message)."""
    schema_doc = _load_state_schema_for_llm()
    if not schema_doc:
        return None, "STATE_SCHEMA_LLM.md not found"
    try:
        from openai import OpenAI
        import httpx
    except ImportError:
        return None, "openai package not installed (pip install openai)"
    api_key = request.headers.get("X-OpenAI-Key") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None, "API key not provided"
    # TEMPORARY: skip SSL verification + ignore env proxy (corporate proxy does MITM)
    http_client = httpx.Client(verify=False, trust_env=False)
    client = OpenAI(
        base_url="https://api-copilot.x5.ru/aigw/v1/",
        api_key=api_key,
        http_client=http_client,
    )
    system = (
        "You are a strict JSON generator. Your only job is to output a single valid JSON object — no markdown, no code fences, no explanation. "
        "The JSON must conform to the following schema and examples. Output nothing but the raw JSON."
    )
    user_msg = f"Generate the Factor Constructor workspace state JSON for this description:\n\n{prompt}"
    try:
        response = client.chat.completions.create(
            model="copilot-code-large",
            messages=[
                {"role": "system", "content": system + "\n\n---\n\n" + schema_doc},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
        )
        text = (response.choices[0].message.content or "").strip()
        if not text:
            return None, "LLM returned empty response"
        # Strip markdown code block if present
        if text.startswith("```"):
            lines = text.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines)
        return json.loads(text), None
    except json.JSONDecodeError as e:
        return None, f"Invalid JSON from LLM: {e}"
    except Exception as e:
        import traceback
        traceback.print_exc(file=sys.stderr)
        err_parts = [type(e).__name__, str(e)]
        if getattr(e, "__cause__", None):
            c = e.__cause__
            err_parts.append(f"cause: {type(c).__name__}: {c}")
        return None, " — ".join(err_parts)


@app.route("/api/generate-state", methods=["POST"])
def api_generate_state():
    """Generate workspace state from natural language using LLM. Body: { \"prompt\": \"...\" }. Optional header: X-OpenAI-Key."""
    data = request.get_json() or {}
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Missing or empty prompt"}), 400
    schema_doc = _load_state_schema_for_llm()
    if not schema_doc:
        return jsonify({"error": "STATE_SCHEMA_LLM.md not found"}), 500
    api_key = request.headers.get("X-OpenAI-Key") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return jsonify({
            "error": "OpenAI API key required. Set OPENAI_API_KEY env or send X-OpenAI-Key header.",
        }), 503
    state, err = _generate_state_via_llm(prompt)
    if err:
        print("[generate-state] LLM error:", err, file=sys.stderr)
        return jsonify({"error": err}), 502
    if state is None:
        return jsonify({"error": "LLM failed to produce valid state JSON"}), 502
    return jsonify({"state": state})


@app.route("/workspace-generator")
def workspace_generator_page():
    return send_from_directory(".", "workspace_generator.html")


# ——— Dataset tab endpoints ———

_dataset_store: Dict[str, pd.DataFrame] = {}


def _infer_column_dtype(values: list, col_name: str) -> str:
    low = col_name.lower()
    if "date" in low or low == "date":
        return "datetime"
    if low.endswith("_id") or low == "id":
        return "str"
    if not values:
        return "str"
    numeric = 0
    integers = 0
    for v in values:
        try:
            f = float(v)
            numeric += 1
            if f == int(f):
                integers += 1
        except (TypeError, ValueError):
            pass
    if numeric == len(values):
        return "int" if integers == len(values) else "float"
    return "str"


def _sanitize_rows(rows: List[Dict]) -> List[Dict]:
    """Ensure every value is a plain Python type that json.dumps can handle (no numpy)."""
    out = []
    for r in rows:
        sr = {}
        for k, v in r.items():
            if v is None:
                sr[k] = None
            elif hasattr(v, "isoformat"):
                sr[k] = v.isoformat() if v else None
            elif isinstance(v, bool):
                sr[k] = bool(v)
            else:
                try:
                    if pd.isna(v):
                        sr[k] = None
                        continue
                except (TypeError, ValueError):
                    pass
                try:
                    f = float(v)
                    if f != f or abs(f) == float("inf"):
                        sr[k] = None
                    elif f == int(f) and not isinstance(v, float):
                        sr[k] = int(f)
                    else:
                        sr[k] = f
                except (TypeError, ValueError):
                    sr[k] = str(v) if not isinstance(v, str) else v
        out.append(sr)
    return out


@app.route("/api/dataset/info", methods=["POST"])
def api_dataset_info():
    """Column metadata, dates array, and preview rows for the Dataset tab."""
    data = request.get_json() or {}
    state = data.get("state") or data
    max_rows = min(int(data.get("max_rows", 10)), 50)
    try:
        # Always build full dataset for column discovery
        # (different groups may produce different columns, e.g. promo)
        import random as _rnd
        full_result = export_preview(state, max_preview_rows=None)
        all_cols = full_result.get("preview_columns", [])
        all_rows = full_result.get("preview_rows", [])
        col_info = []
        for col in all_cols:
            values = [r.get(col) for r in all_rows[:200] if r.get(col) is not None]
            dtype = _infer_column_dtype(values, col)
            col_info.append({"name": col, "dtype": dtype})
        # Preview: random sample of IDs, all dates per ID
        cols = all_cols
        if all_rows and max_rows:
            unique_ids = list({r.get("id") for r in all_rows})
            sampled_ids = set(_rnd.sample(unique_ids, min(max_rows, len(unique_ids))))
            rows = [r for r in all_rows if r.get("id") in sampled_ids]
        else:
            rows = all_rows
        factors_state = state.get("factors", {})
        dl = factors_state.get("dateLeft", "2022-01-01")
        dr = factors_state.get("dateRight", "2023-01-01")
        df_freq = factors_state.get("dateFreq", "W-MON")
        try:
            dates = pd.date_range(dl, dr, freq=df_freq).strftime("%Y-%m-%d").tolist()
        except Exception:
            dates = []
        return jsonify({
            "columns": col_info,
            "dates": dates,
            "preview_rows": _sanitize_rows(rows),
            "preview_columns": cols,
        })
    except Exception as e:
        return jsonify({"error": str(e), "columns": [], "dates": [], "preview_rows": [], "preview_columns": []}), 400


def _eval_lambda_ns():
    """Namespace for eval'd lambda expressions — gives access to numpy, pandas, math."""
    import math
    try:
        import numpy as np
    except ImportError:
        np = None
    return {"__builtins__": __builtins__, "np": np, "pd": pd, "math": math}


@app.route("/api/dataset/preview", methods=["POST"])
def api_dataset_preview():
    """Preview rows with derived columns applied server-side.

    Lambda expressions receive a full DataFrame as ``df`` so that pd.Series
    methods (shift, rolling, cumsum, …) work naturally:
        df['sales'].shift(1)
        np.log1p(df['sales'])
    """
    data = request.get_json() or {}
    state = data.get("state") or data
    derived = data.get("derived_columns", [])
    calendar_features = data.get("calendar_features", [])
    column_config = data.get("column_config", {})
    max_rows = min(int(data.get("max_rows", 10)), 50)
    derived_errors: List[str] = []
    try:
        result = export_preview(state, max_preview_rows=max_rows)
        rows = result.get("preview_rows", [])
        cols = list(result.get("preview_columns", []))

        if rows:
            df_preview = pd.DataFrame(rows)

            # Ensure date column is datetime for calendar/derived expressions
            if "date" in df_preview.columns:
                df_preview["date"] = pd.to_datetime(df_preview["date"], errors="coerce")

            # Apply calendar features
            if calendar_features and "date" in df_preview.columns:
                df_preview = _add_calendar_features(df_preview, calendar_features)
                for cf in calendar_features:
                    if cf in df_preview.columns and cf not in cols:
                        cols.append(cf)

            # Apply derived columns
            if derived:
                ns = _eval_lambda_ns()
                for dc in derived:
                    name = dc.get("name", "")
                    expr = dc.get("expression", "")
                    if not name or not expr:
                        continue
                    try:
                        fn = eval(f"lambda df: {expr}", ns)  # noqa: S307
                    except SyntaxError as e:
                        msg = f"Column '{name}': syntax error — {e}"
                        print(f"[dataset/preview] {msg}", file=sys.stderr)
                        derived_errors.append(msg)
                        df_preview[name] = "SYNTAX_ERR"
                        continue
                    try:
                        df_preview[name] = fn(df_preview)
                    except Exception as e:
                        msg = f"Column '{name}': {type(e).__name__} — {e}"
                        print(f"[dataset/preview] {msg}", file=sys.stderr)
                        derived_errors.append(msg)
                        df_preview[name] = None
                    if name not in cols:
                        cols.append(name)

            # Apply column config (fillna, dtype, encoder)
            for col, cfg in column_config.items():
                if col not in df_preview.columns:
                    continue
                fill = cfg.get("fillna", "none")
                if fill == "mean" and pd.api.types.is_numeric_dtype(df_preview[col]):
                    df_preview[col] = df_preview[col].fillna(df_preview[col].mean())
                elif fill == "median" and pd.api.types.is_numeric_dtype(df_preview[col]):
                    df_preview[col] = df_preview[col].fillna(df_preview[col].median())
                elif fill == "zero":
                    df_preview[col] = df_preview[col].fillna(0)
                elif fill == "ffill":
                    df_preview[col] = df_preview[col].ffill()
                cast = cfg.get("dtype")
                if cast == "int":
                    df_preview[col] = pd.to_numeric(df_preview[col], errors="coerce").fillna(0).astype(int)
                elif cast == "float":
                    df_preview[col] = pd.to_numeric(df_preview[col], errors="coerce")
                elif cast == "str":
                    df_preview[col] = df_preview[col].astype(str)
                encoder = cfg.get("encoder")
                if encoder == "label":
                    df_preview[col] = df_preview[col].astype("category").cat.codes
                elif encoder == "onehot":
                    dummies = pd.get_dummies(df_preview[col], prefix=col)
                    df_preview = df_preview.drop(columns=[col])
                    df_preview = pd.concat([df_preview, dummies], axis=1)
                    cols = [c for c in cols if c != col] + list(dummies.columns)

            rows = df_preview.to_dict(orient="records")

        resp = {
            "preview_columns": cols,
            "preview_rows": _sanitize_rows(rows),
        }
        if derived_errors:
            resp["derived_errors"] = derived_errors
        return jsonify(resp)
    except Exception as e:
        import traceback
        traceback.print_exc(file=sys.stderr)
        return jsonify({"error": str(e), "preview_columns": [], "preview_rows": []}), 400


@app.route("/api/dataset/generate", methods=["POST"])
def api_dataset_generate():
    """Generate full dataset with splits, transforms, column selection. Mode: memory or disk."""
    data = request.get_json() or {}
    state = data.get("state") or data
    config = data.get("config", {})
    mode = config.get("mode", "disk")
    fmt = (config.get("format") or "csv").lower()
    if fmt not in ("csv", "xlsx"):
        fmt = "csv"
    splits = config.get("splits", {})
    selected_columns = config.get("selected_columns")
    derived_columns = config.get("derived_columns", [])
    column_config = config.get("column_config", {})
    calendar_features = config.get("calendar_features", [])

    try:
        df, err = export_full_data(state)
        if err or df is None:
            return jsonify({"error": err or "Failed to generate data"}), 400

        # Ensure date column is datetime for calendar/derived expressions
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")

        # Add calendar/online features derived from date
        if calendar_features and "date" in df.columns:
            df = _add_calendar_features(df, calendar_features)

        if derived_columns:
            ns = _eval_lambda_ns()
            for dc in derived_columns:
                name = dc.get("name", "")
                expr = dc.get("expression", "")
                if not name or not expr:
                    continue
                try:
                    fn = eval(f"lambda df: {expr}", ns)  # noqa: S307
                    df[name] = fn(df)
                except Exception as e:
                    print(f"[dataset/generate] derived column '{name}' failed: {e}", file=sys.stderr)
                    df[name] = None

        for col, cfg in column_config.items():
            if col not in df.columns:
                continue
            fill = cfg.get("fillna", "none")
            if fill == "mean" and pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].mean())
            elif fill == "median" and pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            elif fill == "zero":
                df[col] = df[col].fillna(0)
            elif fill == "ffill":
                df[col] = df[col].ffill()
            elif fill not in ("none", ""):
                try:
                    df[col] = df[col].fillna(float(fill))
                except (ValueError, TypeError):
                    df[col] = df[col].fillna(fill)
            cast = cfg.get("dtype")
            if cast == "int":
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
            elif cast == "float":
                df[col] = pd.to_numeric(df[col], errors="coerce")
            elif cast == "str":
                df[col] = df[col].astype(str)
            encoder = cfg.get("encoder")
            if encoder == "label":
                df[col] = df[col].astype("category").cat.codes
            elif encoder == "onehot":
                dummies = pd.get_dummies(df[col], prefix=col)
                df = df.drop(columns=[col])
                df = pd.concat([df, dummies], axis=1)

        if splits and "date" in df.columns:
            df["__split__"] = "train"
            val_mode = splits.get("val_mode", "sequential")
            train_end = splits.get("train_end")
            val_end = splits.get("val_end")
            if val_mode == "sequential" and train_end and val_end:
                df.loc[df["date"] > train_end, "__split__"] = "val"
                df.loc[df["date"] > val_end, "__split__"] = "test"
            elif val_mode == "random":
                val_segments = splits.get("val_segments", [])
                for seg in val_segments:
                    mask = (df["date"] >= seg["start"]) & (df["date"] <= seg["end"])
                    df.loc[mask, "__split__"] = "val"
                test_start = splits.get("test_start")
                if test_start:
                    df.loc[df["date"] >= test_start, "__split__"] = "test"

        if selected_columns:
            keep = [c for c in selected_columns if c in df.columns]
            if mode == "memory":
                for dc in derived_columns:
                    n = dc.get("name")
                    if n and n in df.columns and n not in keep:
                        keep.append(n)
                for cf in calendar_features:
                    if cf in df.columns and cf not in keep:
                        keep.append(cf)
            if "__split__" in df.columns and "__split__" not in keep:
                keep.append("__split__")
            df = df[keep]

        if mode == "memory":
            key = config.get("name", "dataset")
            _dataset_store[key] = df
            size_mb = round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2)
            return jsonify({"ok": True, "mode": "memory", "name": key, "rows": len(df), "columns": len(df.columns), "size_mb": size_mb})
        elif mode == "uri":
            try:
                import fsspec  # noqa: F401 - for s3:// etc.
            except ImportError:
                return jsonify({"error": "mode=uri requires fsspec. Install: pip install fsspec"}), 500
            output_prefix = config.get("dataset_output_uri") or os.getenv("DATASET_OUTPUT_URI_PREFIX", "file:///tmp/fakedemand_datasets")
            output_prefix = output_prefix.rstrip("/")
            name = config.get("name", "dataset")
            ts = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            dataset_uri = f"{output_prefix}/{name}_{ts}.parquet"
            df.to_parquet(dataset_uri, index=False)
            size_bytes = df.memory_usage(deep=True).sum()
            return jsonify({
                "ok": True,
                "mode": "uri",
                "dataset_uri": dataset_uri,
                "name": name,
                "rows": len(df),
                "columns": len(df.columns),
                "size_bytes": int(size_bytes),
            })
        else:
            buf = BytesIO()
            if fmt == "xlsx":
                try:
                    import openpyxl  # noqa: F401
                except ImportError:
                    return jsonify({"error": "openpyxl required for XLSX"}), 500
                df.to_excel(buf, index=False, engine="openpyxl")
                buf.seek(0)
                return Response(buf.getvalue(), mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": "attachment; filename=dataset.xlsx"})
            else:
                buf.write(df.to_csv(index=False).encode("utf-8"))
                buf.seek(0)
                return Response(buf.getvalue(), mimetype="text/csv; charset=utf-8", headers={"Content-Disposition": "attachment; filename=dataset.csv"})
    except Exception as e:
        import traceback
        traceback.print_exc(file=sys.stderr)
        return jsonify({"error": str(e)}), 400


@app.route("/api/dataset/memory", methods=["GET"])
def api_dataset_memory():
    """Current memory usage: process RSS, system total/available, stored datasets."""
    info = {"process_mb": 0, "total_mb": 0, "available_mb": 0, "percent": 0, "dataset_mb": 0}
    try:
        import psutil
        proc = psutil.Process()
        info["process_mb"] = round(proc.memory_info().rss / 1024 / 1024, 1)
        vm = psutil.virtual_memory()
        info["total_mb"] = round(vm.total / 1024 / 1024, 1)
        info["available_mb"] = round(vm.available / 1024 / 1024, 1)
        info["percent"] = vm.percent
    except ImportError:
        try:
            import resource
            info["process_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        except Exception:
            pass
    total_ds = 0
    for _key, df in _dataset_store.items():
        if hasattr(df, "memory_usage"):
            total_ds += df.memory_usage(deep=True).sum()
    info["dataset_mb"] = round(total_ds / 1024 / 1024, 1)
    info["datasets"] = list(_dataset_store.keys())
    return jsonify(info)


# ——— Models tab endpoints ———

try:
    import mlflow
    import mlflow.sklearn as _mlflow_sklearn
    import mlflow.lightgbm as _mlflow_lightgbm
    _MLFLOW_OK = True
except ImportError:
    _MLFLOW_OK = False
    _mlflow_sklearn = None  # type: ignore[assignment]
    _mlflow_lightgbm = None  # type: ignore[assignment]

try:
    import lightgbm as lgb
    _LGB_OK = True
except ImportError:
    _LGB_OK = False

try:
    from sklearn.linear_model import LinearRegression as _LR
    _SKLEARN_OK = True
except ImportError:
    _SKLEARN_OK = False

_model_runs: Dict[str, Dict[str, Any]] = {}
_run_counter = 0
_LOG_BUFFER_SIZE = 500


def _run_log(run_id: str, message: str, level: str = "info") -> None:
    run = _model_runs.get(run_id)
    if run and "logs" in run:
        run["logs"].append({
            "ts": datetime.datetime.now().isoformat(),
            "level": level,
            "msg": message,
        })


CALENDAR_FEATURES_MAP: Dict[str, Any] = {}  # populated below after pd is available


def _next_run_id() -> str:
    global _run_counter
    _run_counter += 1
    return f"run_{_run_counter:04d}"


def _compute_ml_metrics(y_true: np.ndarray, y_pred: np.ndarray, metric_ids: list) -> Dict[str, float]:
    """Compute requested metrics given true and predicted values."""
    results: Dict[str, float] = {}
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    if len(yt) == 0:
        return {m: float("nan") for m in metric_ids}
    for m in metric_ids:
        if m == "mse":
            results[m] = float(np.mean((yt - yp) ** 2))
        elif m == "rmse":
            results[m] = float(np.sqrt(np.mean((yt - yp) ** 2)))
        elif m == "mae":
            results[m] = float(np.mean(np.abs(yt - yp)))
        elif m == "r2":
            ss_res = np.sum((yt - yp) ** 2)
            ss_tot = np.sum((yt - np.mean(yt)) ** 2)
            results[m] = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        elif m == "mape":
            nonzero = np.abs(yt) > 1e-10
            if nonzero.any():
                results[m] = float(100 * np.mean(np.abs((yt[nonzero] - yp[nonzero]) / yt[nonzero])))
            else:
                results[m] = float("nan")
        else:
            results[m] = float("nan")
    return results


def _train_worker(run_id: str) -> None:
    run = _model_runs[run_id]
    try:
        df_train = run.pop("_df_train")
        df_val = run.pop("_df_val")
        target = run["target"]
        features = run["features"]
        loss = run["loss"]
        all_metrics = list(set(run["metrics_requested"]) | {loss})
        model_type = run["model_type"]
        params = run.get("params", {})

        _run_log(run_id, f"Starting {model_type} training: {len(df_train)} train rows, {len(df_val)} val rows")
        _run_log(run_id, f"Target: {target}, Features: {len(features)}, Loss: {loss}")

        if model_type == "moving_average":
            window = max(1, int(params.get("window_size", 7)))
            _run_log(run_id, f"Moving average with window={window}")
            y_train = df_train[target].values.astype(float)
            y_pred_tr = pd.Series(y_train).shift(1).rolling(window=window, min_periods=1).mean().values
            entry: Dict[str, Any] = {
                "iteration": 1,
                "train": _compute_ml_metrics(y_train, y_pred_tr, all_metrics),
            }
            if len(df_val):
                y_val = df_val[target].values.astype(float)
                full = np.concatenate([y_train, y_val])
                full_pred = pd.Series(full).shift(1).rolling(window=window, min_periods=1).mean().values
                entry["val"] = _compute_ml_metrics(y_val, full_pred[len(y_train):], all_metrics)
            run["metrics_history"].append(entry)
            run["_model_obj"] = {"type": "moving_average", "window": window}
            _run_log(run_id, f"Moving average done. Train {loss}: {entry['train'].get(loss, '?')}")

        else:
            # Auto-encode categorical/string features as integers
            cat_cols = [col for col in features if not pd.api.types.is_numeric_dtype(df_train[col])]
            if cat_cols:
                _run_log(run_id, f"Encoding {len(cat_cols)} categorical features: {cat_cols}")
            for col in cat_cols:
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
                _run_log(run_id, "Fitting Linear Regression...")
                model = _LR(fit_intercept=params.get("fit_intercept", True))
                model.fit(X_train, y_train)
                entry = {"iteration": 1, "train": _compute_ml_metrics(y_train, model.predict(X_train), all_metrics)}
                if X_val is not None:
                    entry["val"] = _compute_ml_metrics(y_val, model.predict(X_val), all_metrics)
                run["metrics_history"].append(entry)
                run["_model_obj"] = model
                _run_log(run_id, f"Linear Regression done. Train {loss}: {entry['train'].get(loss, '?')}")

            elif model_type == "lightgbm":
                n_est = max(1, int(params.get("n_estimators", 100)))
                _run_log(run_id, f"Fitting LightGBM: {n_est} estimators, lr={params.get('learning_rate', 0.1)}")
                lgb_params = {
                    "n_estimators": n_est,
                    "learning_rate": float(params.get("learning_rate", 0.1)),
                    "max_depth": int(params.get("max_depth", -1)),
                    "num_leaves": int(params.get("num_leaves", 31)),
                    "verbose": -1,
                    "n_jobs": -1,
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
                    e: Dict[str, Any] = {
                        "iteration": it + 1,
                        "train": _compute_ml_metrics(y_train, tr_pred, all_metrics),
                    }
                    if X_val is not None:
                        e["val"] = _compute_ml_metrics(y_val, booster.predict(X_val), all_metrics)
                    run["metrics_history"].append(e)
                    tr_loss = e["train"].get(loss, "?")
                    val_loss = e.get("val", {}).get(loss, "—")
                    _run_log(run_id, f"Iter {it + 1}/{n_est}: train_{loss}={tr_loss}, val_{loss}={val_loss}")

                _lgb_cb.order = 100  # type: ignore[attr-defined]
                model.fit(X_train, y_train, callbacks=[_lgb_cb])
                run["_model_obj"] = model
                _run_log(run_id, f"LightGBM fitting complete ({n_est} iterations)")

        # MLflow logging
        if _MLFLOW_OK:
            try:
                _run_log(run_id, "Logging to MLflow...")
                mlflow.set_tracking_uri(f"file://{ROOT / 'mlruns'}")
                mlflow.set_experiment("factor_constructor")
                with mlflow.start_run(run_name=f"{run['model_type']}_{run_id}") as mlrun:
                    mlflow.log_params({
                        **run["params"],
                        "model_type": run["model_type"],
                        "target": run["target"],
                        "loss": run["loss"],
                    })
                    final = metrics_history[-1] if metrics_history else {}
                    for split in ("train", "val"):
                        for k, v in final.get(split, {}).items():
                            if v is not None:
                                mlflow.log_metric(f"{split}_{k}", v)
                    run["mlflow_run_id"] = mlrun.info.run_id
                _run_log(run_id, f"MLflow run: {mlrun.info.run_id}")
            except Exception as exc:
                _run_log(run_id, f"MLflow logging failed: {exc}", level="warn")
        run["status"] = "completed"
        run["completed_at"] = datetime.datetime.now().isoformat()
        _run_log(run_id, "Training completed successfully")
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        run["status"] = "failed"
        run["error"] = str(exc)
        run["completed_at"] = datetime.datetime.now().isoformat()
        _run_log(run_id, f"Training FAILED: {exc}", level="error")


@app.route("/api/models/registry", methods=["GET"])
def api_models_registry():
    models = [
        {
            "id": "linear_regression",
            "name": "Linear Regression",
            "desc": "Classic OLS — fast, interpretable, no hyperparameters to tune.",
            "params": [{"name": "fit_intercept", "type": "bool", "default": True, "label": "Fit intercept"}],
            "available": _SKLEARN_OK,
        },
        {
            "id": "lightgbm",
            "name": "LightGBM",
            "desc": "Gradient boosting on decision trees — powerful, handles non-linearity.",
            "params": [
                {"name": "n_estimators", "type": "int", "default": 100, "min": 1, "max": 10000, "label": "Estimators"},
                {"name": "learning_rate", "type": "float", "default": 0.1, "min": 0.001, "max": 1.0, "step": 0.01, "label": "Learning rate"},
                {"name": "max_depth", "type": "int", "default": -1, "min": -1, "max": 100, "label": "Max depth"},
                {"name": "num_leaves", "type": "int", "default": 31, "min": 2, "max": 1000, "label": "Leaves"},
            ],
            "available": _LGB_OK,
        },
        {
            "id": "moving_average",
            "name": "Moving Average",
            "desc": "Rolling-window mean — simple baseline for time-series.",
            "params": [{"name": "window_size", "type": "int", "default": 7, "min": 1, "max": 1000, "label": "Window size"}],
            "available": True,
        },
    ]
    losses = [{"id": "mse", "name": "MSE"}, {"id": "rmse", "name": "RMSE"}, {"id": "mae", "name": "MAE"}]
    metrics = [
        {"id": "mse", "name": "MSE", "formula": "1/n · Σ(yᵢ − ŷᵢ)²"},
        {"id": "rmse", "name": "RMSE", "formula": "√(1/n · Σ(yᵢ − ŷᵢ)²)"},
        {"id": "mae", "name": "MAE", "formula": "1/n · Σ|yᵢ − ŷᵢ|"},
        {"id": "r2", "name": "R²", "formula": "1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²"},
        {"id": "mape", "name": "MAPE", "formula": "100/n · Σ|yᵢ − ŷᵢ| / |yᵢ|"},
    ]
    return jsonify({"models": models, "losses": losses, "metrics": metrics})


@app.route("/api/models/datasets", methods=["GET"])
def api_models_datasets():
    out = []
    for name, df in _dataset_store.items():
        cols = [{"name": c, "dtype": str(df[c].dtype), "numeric": bool(pd.api.types.is_numeric_dtype(df[c]))} for c in df.columns]
        out.append({"name": name, "rows": len(df), "cols": cols, "has_split": "__split__" in df.columns})
    return jsonify({"datasets": out})


def _train_allowlist_prefixes():
    raw = os.getenv("DATASET_URI_ALLOWLIST", "").strip()
    if not raw:
        return []
    return [p.strip() for p in raw.split(",") if p.strip()]


@app.route("/api/models/train", methods=["POST"])
def api_models_train():
    data = request.get_json() or {}
    dataset_uri = data.get("dataset_uri")

    # Async path: train from dataset_uri (Celery)
    if dataset_uri:
        if not _CELERY_OK:
            return jsonify({"error": "Async training (dataset_uri) requires celery. Install: pip install celery[redis]"}), 503
        model_type = data.get("model_type", "lightgbm")
        if model_type not in ("linear_regression", "lightgbm", "moving_average"):
            return jsonify({"error": f"Unknown model_type: {model_type}"}), 400
        if model_type == "lightgbm" and not _LGB_OK:
            return jsonify({"error": "LightGBM is not installed"}), 400
        if model_type == "linear_regression" and not _SKLEARN_OK:
            return jsonify({"error": "scikit-learn is not installed"}), 400
        target = data.get("target", "")
        if not target:
            return jsonify({"error": "Target column required"}), 400
        allowlist = _train_allowlist_prefixes()
        if allowlist and not _validate_uri_allowlist(dataset_uri, allowlist):
            return jsonify({"error": f"dataset_uri not in allowlist"}), 400
        model_output_uri = data.get("model_output_uri") or os.getenv("MODEL_OUTPUT_URI_PREFIX", "file:///tmp/fakedemand_models")
        if allowlist and not _validate_uri_allowlist(model_output_uri, allowlist):
            return jsonify({"error": "model_output_uri not in allowlist"}), 400
        payload = {
            "dataset_uri": dataset_uri,
            "model_type": model_type,
            "target": target,
            "features": data.get("features", []),
            "params": data.get("params", {}),
            "loss": data.get("loss", "mse"),
            "metrics": data.get("metrics", ["mse", "mae"]),
            "forecast_horizon": data.get("forecast_horizon", 1),
            "calendar_features": data.get("calendar_features", []),
            "future_features": data.get("future_features", []),
            "model_output_uri": model_output_uri,
        }
        result = _train_model_task.delay(payload)
        return jsonify({"task_id": result.id, "status": "queued"}), 202

    # In-process path: train from in-memory dataset
    ds_name = data.get("dataset")
    if not ds_name or ds_name not in _dataset_store:
        return jsonify({"error": f'Dataset "{ds_name}" not in memory. Generate it on the Dataset tab with "Load to memory" first.'}), 400
    model_type = data.get("model_type", "")
    if model_type not in ("linear_regression", "lightgbm", "moving_average"):
        return jsonify({"error": f"Unknown model: {model_type}"}), 400
    if model_type == "lightgbm" and not _LGB_OK:
        return jsonify({"error": "LightGBM is not installed"}), 400
    if model_type == "linear_regression" and not _SKLEARN_OK:
        return jsonify({"error": "scikit-learn is not installed"}), 400
    target = data.get("target", "")
    features = data.get("features", [])
    forecast_horizon = max(1, int(data.get("forecast_horizon", 1)))
    calendar_features = data.get("calendar_features", [])
    future_features = data.get("future_features", [])

    if not target:
        return jsonify({"error": "Target column required"}), 400

    df = _dataset_store[ds_name].copy()

    # Ensure date column is datetime
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Add calendar features
    if calendar_features:
        df = _add_calendar_features(df, calendar_features)

    if target not in df.columns:
        return jsonify({"error": f"Target column '{target}' not in dataset"}), 400

    # Auto-detect features: ALL columns except target, __split__, date
    if not features and model_type != "moving_average":
        skip = {target, "__split__", "date"}
        features = [c for c in df.columns if c not in skip]
    if not features and model_type != "moving_average":
        return jsonify({"error": "No feature columns found in dataset"}), 400

    # If horizon > 1 and not moving average, expand dataset
    if forecast_horizon > 1 and model_type != "moving_average":
        # Validate future_features: only columns in df, not target
        future_features = [f for f in future_features if f in df.columns and f != target]
        df = _expand_for_horizons(df, target, forecast_horizon, future_features=future_features)
        if "horizon" not in features:
            features = features + ["horizon"]

    needed = [target] + features if model_type != "moving_average" else [target]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        return jsonify({"error": f"Missing columns: {missing}"}), 400

    if "__split__" in df.columns:
        df_train = df[df["__split__"] == "train"].copy()
        df_val = df[df["__split__"] == "val"].copy()
    else:
        n = int(len(df) * 0.8)
        df_train, df_val = df.iloc[:n].copy(), df.iloc[n:].copy()

    df_train = df_train.dropna(subset=needed)
    df_val = df_val.dropna(subset=needed)
    if len(df_train) == 0:
        return jsonify({"error": "No training rows after removing NaN"}), 400

    run_id = _next_run_id()
    _model_runs[run_id] = {
        "status": "running",
        "model_type": model_type,
        "params": data.get("params", {}),
        "target": target,
        "features": features,
        "forecast_horizon": forecast_horizon,
        "calendar_features": calendar_features,
        "future_features": future_features,
        "loss": data.get("loss", "mse"),
        "metrics_requested": data.get("metrics", ["mse", "mae"]),
        "metrics_history": [],
        "_model_obj": None,
        "error": None,
        "dataset": ds_name,
        "train_rows": len(df_train),
        "val_rows": len(df_val),
        "mlflow_run_id": None,
        "started_at": datetime.datetime.now().isoformat(),
        "completed_at": None,
        "logs": collections.deque(maxlen=_LOG_BUFFER_SIZE),
        "_df_train": df_train,
        "_df_val": df_val,
    }
    threading.Thread(target=_train_worker, args=(run_id,), daemon=True).start()
    return jsonify({"run_id": run_id, "status": "running", "train_rows": len(df_train), "val_rows": len(df_val)})


@app.route("/api/models/status/<run_id>", methods=["GET"])
def api_models_status(run_id):
    run = _model_runs.get(run_id)
    if not run:
        return jsonify({"error": "Run not found"}), 404
    return jsonify({
        "run_id": run_id,
        "status": run["status"],
        "model_type": run["model_type"],
        "params": run["params"],
        "target": run["target"],
        "features": run["features"],
        "loss": run["loss"],
        "metrics_requested": run["metrics_requested"],
        "metrics_history": run["metrics_history"],
        "train_rows": run.get("train_rows", 0),
        "val_rows": run.get("val_rows", 0),
        "error": run["error"],
        "mlflow_run_id": run.get("mlflow_run_id"),
        "started_at": run.get("started_at"),
        "completed_at": run.get("completed_at"),
    })


@app.route("/api/models/runs", methods=["GET"])
def api_models_runs():
    """List all training runs for the Runs tab."""
    runs = []
    for rid, run in _model_runs.items():
        final_metrics = None
        if run["metrics_history"]:
            final_metrics = run["metrics_history"][-1]
        runs.append({
            "run_id": rid,
            "status": run["status"],
            "model_type": run["model_type"],
            "target": run["target"],
            "dataset": run.get("dataset", ""),
            "started_at": run.get("started_at"),
            "completed_at": run.get("completed_at"),
            "train_rows": run.get("train_rows", 0),
            "val_rows": run.get("val_rows", 0),
            "error": run["error"],
            "loss": run["loss"],
            "final_metrics": final_metrics,
        })
    runs.reverse()
    return jsonify({"runs": runs})


@app.route("/api/models/logs/<run_id>", methods=["GET"])
def api_models_logs(run_id):
    """Return log lines for a run, optionally after a cursor index."""
    run = _model_runs.get(run_id)
    if not run:
        return jsonify({"error": "Run not found"}), 404
    after = int(request.args.get("after", 0))
    logs = list(run.get("logs", []))
    new_logs = logs[after:]
    return jsonify({
        "run_id": run_id,
        "logs": new_logs,
        "cursor": after + len(new_logs),
        "status": run["status"],
    })


@app.route("/api/models/save/<run_id>", methods=["POST"])
def api_models_save(run_id):
    run = _model_runs.get(run_id)
    if not run:
        return jsonify({"error": "Run not found"}), 404
    if run["status"] != "completed":
        return jsonify({"error": "Training not finished"}), 400
    data = request.get_json() or {}
    name = data.get("name", f"{run['model_type']}_{run_id}")

    if _MLFLOW_OK and run.get("mlflow_run_id"):
        try:
            mlflow.set_tracking_uri(f"file://{ROOT / 'mlruns'}")
            with mlflow.start_run(run_id=run["mlflow_run_id"]):
                obj = run.get("_model_obj")
                try:
                    if run["model_type"] == "lightgbm" and _LGB_OK and _mlflow_lightgbm:
                        _mlflow_lightgbm.log_model(obj, artifact_path="model")
                    elif run["model_type"] == "linear_regression" and _SKLEARN_OK and _mlflow_sklearn:
                        _mlflow_sklearn.log_model(obj, artifact_path="model")
                    else:
                        mlflow.log_dict(obj if isinstance(obj, dict) else {"info": str(obj)}, "model/model.json")
                except Exception:
                    mlflow.log_dict({"model_type": run["model_type"]}, "model/fallback.json")
                mlflow.set_tag("model_name", name)
            return jsonify({"ok": True, "msg": f'Saved "{name}" \u2192 MLflow run {run["mlflow_run_id"]}'})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500

    import pickle as _pkl
    save_dir = ROOT / "saved_models"
    save_dir.mkdir(exist_ok=True)
    fpath = save_dir / f"{name}.pkl"
    with open(fpath, "wb") as fh:
        meta_keys = ("model_type", "params", "target", "features", "metrics_history", "forecast_horizon", "calendar_features", "future_features")
        _pkl.dump(
            {"model": run.get("_model_obj"), "meta": {k: run[k] for k in meta_keys if k in run}},
            fh,
        )
    return jsonify({"ok": True, "msg": f"Saved to {fpath}"})


# ——— Evaluation tab endpoints ———

def _load_model_from_store(model_name: str):
    """Return (model_obj, model_meta) or (None, None)."""
    import pickle as _pkl
    for run_id, run in _model_runs.items():
        name = f"{run['model_type']}_{run_id}"
        if name == model_name and run["status"] == "completed":
            meta = {k: run[k] for k in ("model_type", "features", "target", "forecast_horizon", "calendar_features") if k in run}
            return run.get("_model_obj"), meta
    fpath = ROOT / "saved_models" / f"{model_name}.pkl"
    if fpath.exists():
        with open(fpath, "rb") as fh:
            saved = _pkl.load(fh)
        return saved.get("model"), saved.get("meta", {})
    return None, None


def _resample_to_freq(obj: Any, granularity: str) -> Any:
    """Resample a date-indexed Series or DataFrame to monthly/quarterly, with pandas version fallback."""
    if granularity == "M":
        rules = ["ME", "M"]
    elif granularity == "Q":
        rules = ["QE", "Q"]
    else:
        return obj
    for rule in rules:
        try:
            return obj.resample(rule).sum()
        except ValueError:
            continue
    return obj


@app.route("/api/eval/datasets", methods=["GET"])
def api_eval_datasets():
    """List datasets currently loaded into memory."""
    result = []
    for name, df in _dataset_store.items():
        split_info: Dict[str, Any] = {}
        if "__split__" in df.columns and "date" in df.columns:
            for sp in ("train", "val", "test"):
                mask = df["__split__"] == sp
                if mask.any():
                    split_info[sp] = {
                        "start": str(df.loc[mask, "date"].min()),
                        "end": str(df.loc[mask, "date"].max()),
                        "rows": int(mask.sum()),
                    }
        cat_cols = [c for c in df.columns
                    if c not in ("date", "id", "__split__")
                    and (c.endswith("_id") or "_level_" in c)]
        filter_options: Dict[str, List[str]] = {}
        for c in cat_cols:
            filter_options[c] = sorted(df[c].dropna().astype(str).unique().tolist())[:200]
        result.append({
            "name": name,
            "rows": len(df),
            "cols": list(df.columns),
            "split_info": split_info,
            "filter_options": filter_options,
        })
    return jsonify({"datasets": result})


@app.route("/api/eval/saved-models", methods=["GET"])
def api_eval_saved_models():
    """List all saved models (pkl files + completed in-memory runs)."""
    import pickle as _pkl
    models = []
    save_dir = ROOT / "saved_models"
    if save_dir.exists():
        for f in sorted(save_dir.glob("*.pkl")):
            try:
                with open(f, "rb") as fh:
                    saved_data = _pkl.load(fh)
                meta = saved_data.get("meta", {})
                models.append({
                    "name": f.stem,
                    "source": "file",
                    "model_type": meta.get("model_type", "unknown"),
                    "target": meta.get("target", ""),
                    "features": meta.get("features", []),
                    "forecast_horizon": meta.get("forecast_horizon", 1),
                    "calendar_features": meta.get("calendar_features", []),
                })
            except Exception:
                models.append({"name": f.stem, "source": "file", "model_type": "unknown",
                                "target": "", "features": [], "forecast_horizon": 1, "calendar_features": []})
    for run_id, run in _model_runs.items():
        if run["status"] == "completed":
            models.append({
                "name": f"{run['model_type']}_{run_id}",
                "source": "memory",
                "run_id": run_id,
                "model_type": run["model_type"],
                "target": run.get("target", ""),
                "features": run.get("features", []),
                "forecast_horizon": run.get("forecast_horizon", 1),
                "calendar_features": run.get("calendar_features", []),
            })
    return jsonify({"models": models})


def _apply_dim_filters(df: pd.DataFrame, dim_filters: Dict[str, List[str]]) -> pd.DataFrame:
    """Apply multi-select filters: keep rows where col is in the selected set."""
    for col, values in (dim_filters or {}).items():
        if col in df.columns and values:
            df = df[df[col].astype(str).isin([str(v) for v in values])]
    return df


@app.route("/api/eval/data", methods=["POST"])
def api_eval_data():
    """Return aggregated evaluation data from an in-memory dataset."""
    req = request.get_json() or {}
    ds_name = req.get("dataset")
    dim_filters = req.get("dim_filters") or {}
    granularity = req.get("granularity", "D")
    date_from = req.get("date_from")
    date_to = req.get("date_to")

    if not ds_name or ds_name not in _dataset_store:
        return jsonify({"error": f'Dataset "{ds_name}" not in memory. Load a dataset first.'}), 400

    df = _dataset_store[ds_name].copy()

    # Build filter options BEFORE filtering (so user sees all possibilities)
    cat_cols = [c for c in df.columns
                if c not in ("date", "id", "__split__")
                and (c.endswith("_id") or "_level_" in c)]
    filter_options: Dict[str, List[str]] = {}
    for c in cat_cols:
        filter_options[c] = sorted(df[c].dropna().astype(str).unique().tolist())[:200]

    # Date range filter
    if date_from and "date" in df.columns:
        df = df[df["date"] >= date_from]
    if date_to and "date" in df.columns:
        df = df[df["date"] <= date_to]

    # Multi-select dimension filters
    df = _apply_dim_filters(df, dim_filters)

    # Split info (boundaries from __split__ col)
    split_info: Dict[str, Any] = {}
    if "__split__" in df.columns and "date" in df.columns:
        for sp in ("train", "val", "test"):
            mask = df["__split__"] == sp
            if mask.any():
                split_info[sp] = {
                    "start": str(df.loc[mask, "date"].min()),
                    "end": str(df.loc[mask, "date"].max()),
                }

    # Aggregate numerics by date
    numeric_cols = [c for c in df.select_dtypes(include=["number"]).columns
                    if c not in ("id",) and not c.startswith("__")]
    if "date" in df.columns and numeric_cols:
        df_agg = df.groupby("date")[numeric_cols].sum().reset_index().sort_values("date")
    else:
        df_agg = df.copy()

    # Resample to granularity
    if granularity in ("M", "Q") and "date" in df_agg.columns and len(df_agg) > 0:
        df_agg["date"] = pd.to_datetime(df_agg["date"])
        tmp = df_agg.set_index("date")[numeric_cols]
        resampled = _resample_to_freq(tmp, granularity)
        if isinstance(resampled, pd.DataFrame):
            resampled = resampled.reset_index()
            resampled["date"] = resampled["date"].dt.strftime("%Y-%m-%d")
            df_agg = resampled
        else:
            df_agg["date"] = df_agg["date"].dt.strftime("%Y-%m-%d")
    elif granularity == "W" and "date" in df_agg.columns and len(df_agg) > 0:
        df_agg["date"] = pd.to_datetime(df_agg["date"])
        tmp = df_agg.set_index("date")[numeric_cols]
        try:
            resampled = tmp.resample("W").sum().reset_index()
        except Exception:
            resampled = df_agg
        resampled["date"] = pd.to_datetime(resampled["date"]).dt.strftime("%Y-%m-%d")
        df_agg = resampled
    elif "date" in df_agg.columns:
        df_agg["date"] = df_agg["date"].astype(str)

    dates = df_agg["date"].tolist() if "date" in df_agg.columns else []
    columns: Dict[str, List] = {}
    for col in df_agg.columns:
        if col not in ("date", "id") and not col.startswith("__"):
            vals = df_agg[col].tolist()
            columns[col] = [None if (isinstance(v, float) and (v != v or abs(v) == float("inf"))) else v for v in vals]

    return jsonify({
        "dates": dates,
        "columns": columns,
        "column_names": list(columns.keys()),
        "filter_options": filter_options,
        "split_info": split_info,
    })


@app.route("/api/eval/predict", methods=["POST"])
def api_eval_predict():
    """Horizon-aware prediction from a saved model."""
    import pickle as _pkl  # noqa: F811
    req = request.get_json() or {}
    model_name = req.get("model_name")
    ds_name = req.get("dataset")
    cutoff_idx = int(req.get("cutoff_idx", 0))
    chart_dates = req.get("dates") or []
    granularity = req.get("granularity", "D")
    dim_filters = req.get("dim_filters") or {}
    features_data = req.get("features")  # for moving_average fallback

    if not model_name:
        return jsonify({"error": "model_name required"}), 400

    model_obj, model_meta = _load_model_from_store(model_name)
    if model_obj is None:
        return jsonify({"error": f"Model '{model_name}' not found"}), 404

    model_type = model_meta.get("model_type", "")
    model_features = model_meta.get("features", [])
    target = model_meta.get("target", "sales")
    forecast_horizon = int(model_meta.get("forecast_horizon", 1))
    cal_features = model_meta.get("calendar_features", [])
    future_features = model_meta.get("future_features", [])

    try:
        # ── Moving Average ──────────────────────────────────────────────────
        if model_type == "moving_average":
            # Use aggregated series from frontend (chart data)
            if not features_data:
                return jsonify({"error": "features data required for moving_average"}), 400
            df_feat = pd.DataFrame(features_data)
            target_col = next((c for c in df_feat.columns if c.lower() == target.lower()), None)
            if target_col is None or target_col not in df_feat.columns:
                return jsonify({"error": f"Target column '{target}' not in chart data"}), 400
            series = pd.Series(df_feat[target_col].values.astype(float)).ffill().fillna(0).values
            window = model_obj.get("window", 7) if isinstance(model_obj, dict) else 7
            n_steps = max(forecast_horizon, len(series) - cutoff_idx)
            predicted: List[Optional[float]] = []
            hist = list(series[:cutoff_idx])
            for _ in range(n_steps):
                w = hist[-window:] if len(hist) >= window else hist
                val = float(np.mean(w)) if w else 0.0
                predicted.append(round(val, 4))
                hist.append(val)
            # Align to chart_dates from cutoff_idx
            aligned = predicted[: len(chart_dates) - cutoff_idx]
            return jsonify({"predictions": aligned, "start_idx": cutoff_idx})

        # ── LightGBM / LinearRegression ─────────────────────────────────────
        if not ds_name or ds_name not in _dataset_store:
            return jsonify({"error": f'Dataset "{ds_name}" not in memory for prediction.'}), 400

        if cutoff_idx >= len(chart_dates):
            return jsonify({"predictions": [], "start_idx": cutoff_idx})

        cutoff_date_str = chart_dates[cutoff_idx]
        cutoff_ts = pd.Timestamp(cutoff_date_str)

        df_full = _dataset_store[ds_name].copy()
        df_full = _apply_dim_filters(df_full, dim_filters)
        if cal_features:
            df_full = _add_calendar_features(df_full, cal_features)
        df_full["date"] = pd.to_datetime(df_full["date"])

        # For horizon model: take features AT cutoff date, predict h steps ahead
        # For non-horizon model: predict on all dates >= cutoff, aggregate
        if forecast_horizon > 1 and "horizon" in model_features:
            # Rows at the cutoff date
            df_at_cutoff = df_full[df_full["date"] == cutoff_ts].copy()
            if len(df_at_cutoff) == 0:
                # Use nearest available date <= cutoff
                df_before = df_full[df_full["date"] <= cutoff_ts]
                if len(df_before) == 0:
                    return jsonify({"predictions": [], "start_idx": cutoff_idx})
                last_date = df_before["date"].max()
                df_at_cutoff = df_full[df_full["date"] == last_date].copy()

            cmap = _build_calendar_features_map()
            # Entity columns for aligning future features per entity
            _entity_cols = [c for c in df_at_cutoff.columns
                            if c.endswith("_id") or "_level_" in c or c == "id"]
            predictions_by_date: Dict[str, float] = {}
            # Use granularity-aware step size so horizon=12 means 12 periods
            _gran_offset_map = {"D": "D", "W": "W", "M": "MS", "Q": "QS"}
            _step_freq = _gran_offset_map.get(granularity, "D")
            for h in range(1, forecast_horizon + 1):
                part = df_at_cutoff.copy()
                part["horizon"] = h
                pred_date = cutoff_ts + pd.tseries.frequencies.to_offset(_step_freq) * h  # type: ignore[operator]
                # Update calendar features for predicted date
                if cal_features:
                    pred_dates_ser = pd.Series([pred_date] * len(part))
                    for feat in cal_features:
                        if feat in cmap:
                            part[feat] = cmap[feat](pred_dates_ser).values
                # Substitute future-safe features with their value at the forecast date (t+h)
                if future_features:
                    df_at_pred = df_full[df_full["date"] == pred_date]
                    if len(df_at_pred) > 0:
                        merge_cols = [c for c in _entity_cols if c in df_at_pred.columns]
                        for feat in future_features:
                            if feat not in part.columns or feat not in df_at_pred.columns:
                                continue
                            if merge_cols:
                                tmp = (df_at_pred[merge_cols + [feat]]
                                       .drop_duplicates(subset=merge_cols)
                                       .rename(columns={feat: "_ff_"}))
                                part = part.merge(tmp, on=merge_cols, how="left")
                                part[feat] = part["_ff_"].where(part["_ff_"].notna(), part[feat])
                                part = part.drop(columns=["_ff_"])
                            else:
                                future_val = df_at_pred[feat].mean()
                                if np.isfinite(future_val):
                                    part[feat] = future_val
                available = [f for f in model_features if f in part.columns]
                if not available:
                    continue
                for col in available:
                    if not pd.api.types.is_numeric_dtype(part[col]):
                        part[col] = pd.Categorical(part[col]).codes
                X = part[available].values.astype(float)
                X = np.nan_to_num(X, nan=0, posinf=0, neginf=0)
                preds = model_obj.predict(X)
                pred_date_str = pred_date.strftime("%Y-%m-%d")
                predictions_by_date[pred_date_str] = round(float(preds.sum()), 4)

            # Aggregate daily predictions to chart granularity before mapping
            if granularity in ("W", "M", "Q") and predictions_by_date:
                s = pd.Series(predictions_by_date)
                s.index = pd.to_datetime(s.index)
                s = s.sort_index()
                if granularity == "W":
                    try:
                        s = s.resample("W").sum()
                    except Exception:
                        pass
                else:
                    s = _resample_to_freq(s, granularity)
                predictions_by_date = {d.strftime("%Y-%m-%d"): round(float(v), 4) for d, v in s.items()}

            # Map to chart_dates starting AFTER cutoff (horizon h=1 is first step ahead)
            start = cutoff_idx + 1
            target_dates = chart_dates[start: start + forecast_horizon]
            result_preds = [round(predictions_by_date.get(d, 0.0), 4) for d in target_dates]
            return jsonify({"predictions": result_preds, "start_idx": start})

        else:
            # No horizon feature – predict on every row from cutoff date onward and aggregate
            df_after = df_full[df_full["date"] >= cutoff_ts].copy()
            if len(df_after) == 0:
                return jsonify({"predictions": [0.0] * (len(chart_dates) - cutoff_idx), "start_idx": cutoff_idx})
            available = [f for f in model_features if f in df_after.columns and f != "horizon"]
            if not available:
                return jsonify({"error": f"No model features in dataset. Model needs: {model_features}"}), 400
            for col in available:
                if not pd.api.types.is_numeric_dtype(df_after[col]):
                    df_after[col] = pd.Categorical(df_after[col]).codes
            X = df_after[available].values.astype(float)
            X = np.nan_to_num(X, nan=0, posinf=0, neginf=0)
            df_after["_pred"] = model_obj.predict(X)
            target_dates = chart_dates[cutoff_idx:]
            if granularity in ("M", "Q"):
                s = df_after.set_index("date")["_pred"]
                resampled_s = _resample_to_freq(s, granularity)
                pred_map = {d.strftime("%Y-%m-%d"): round(float(v), 4) for d, v in resampled_s.items()}
            elif granularity == "W":
                s = df_after.set_index("date")["_pred"]
                try:
                    resampled_s = s.resample("W").sum()
                except Exception:
                    resampled_s = s
                pred_map = {d.strftime("%Y-%m-%d"): round(float(v), 4) for d, v in resampled_s.items()}
            else:
                pred_map = {
                    d.strftime("%Y-%m-%d"): round(float(v), 4)
                    for d, v in df_after.groupby("date")["_pred"].sum().items()
                }
            result_preds = [pred_map.get(d, 0.0) for d in target_dates]
            return jsonify({"predictions": result_preds, "start_idx": cutoff_idx})

    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        return jsonify({"error": str(exc)}), 400


@app.route("/api/eval/hierarchy-info", methods=["POST"])
def api_eval_hierarchy_info():
    """Return hierarchy tree structure for building selectors."""
    req = request.get_json() or {}
    state = req.get("state") or req
    state_hier = state.get("hier") or {}
    hierarchies = state_hier.get("hierarchies") or []
    result = []
    for h in hierarchies:
        tree = h.get("tree") or h.get("children") or []

        def collect_levels(nodes, depth=0):
            items = []
            for n in nodes:
                items.append({"id": n.get("id", ""), "name": n.get("name", ""), "depth": depth})
                children = n.get("children") or n.get("tree") or []
                items.extend(collect_levels(children, depth + 1))
            return items

        result.append({"id": h.get("id", ""), "name": h.get("name", ""), "nodes": collect_levels(tree)})
    return jsonify({"hierarchies": result})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=True, threaded=True)
