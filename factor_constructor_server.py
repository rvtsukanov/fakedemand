#!/usr/bin/env python3
"""
Backend for the Factor Constructor web app.

Serves:
- GET /api/factors — list of factor types with __init__ parameter schemas
- POST /api/compute — compute a single row with given factor chain; returns dates + series to plot

Run: python factor_constructor_server.py
Then open factor_constructor.html in a browser (or serve it from the same origin).
"""

import inspect
import json
import datetime
import sqlite3
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

from flask import Flask, request, jsonify, send_from_directory, Response
from flask_cors import CORS
import pandas as pd

# Import after we may have changed into project directory
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB_PATH = ROOT / "factor_state.db"

from fakedemand.series import Row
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


def _build_hierarchy_axis(hier: Dict) -> Tuple[int, List[str], Dict[str, set]]:
    """
    Build axis for one hierarchy: total N, index -> leaf node_id list, node_id -> descendants set.
    hier: { id, name, n, tree: [ { id, name, weight, children: [] } ] }
    """
    tree = hier.get("tree") or hier.get("children") or []
    raw_n = hier.get("n")
    N = int(raw_n) if raw_n is not None and str(raw_n).strip() != "" else 0
    if N <= 0:
        N = 1
    ordered_leaves = _hier_assign_counts_to_leaves(tree, N)  # [(node_id, count), ...]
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
    return N, index_to_node_id, node_to_descendants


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
        N, index_to_node, _ = _build_hierarchy_axis(h)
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
        rem = i
        node_ids = {}
        for idx, (hier_id, N, index_to_node) in enumerate(axes):
            stride = strides[idx]
            dim_index = (rem // stride) % N
            node_ids[hier_id] = index_to_node[dim_index] if dim_index < len(index_to_node) else ""
            rem %= stride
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
    """Merge factor chains from standard group + all groups that apply to this row (multiply = concatenate chains)."""
    standard = state_groups.get("standardGroup") or {}
    groups_list = state_groups.get("groups") or []
    scenarios = state_factors.get("scenarios") or []
    scenario_by_id = {s["id"]: s for s in scenarios if s.get("id")}

    hierarchy_ids = [hid for hid, _ in hier_axes]
    applicable = _groups_apply_to_row(row_nodes_by_hier, standard, groups_list, hier_axes, hierarchy_ids)
    merged = []
    # Standard group index 0
    if applicable and 0 in applicable:
        sid = standard.get("factorId") or standard.get("factor_id")
        if sid and sid in scenario_by_id:
            overrides = _param_overrides_from_group(standard)
            merged.extend(_scenario_to_factor_chain(scenario_by_id[sid], overrides))
    for gi in applicable:
        if gi <= 0:
            continue
        g = groups_list[gi - 1]
        sid = g.get("factorId") or g.get("factor_id")
        if not sid or sid not in scenario_by_id:
            continue
        overrides = _param_overrides_from_group(g)
        merged.extend(_scenario_to_factor_chain(scenario_by_id[sid], overrides))
    return merged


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


def export_stats(state: Dict) -> Dict[str, Any]:
    """Return total_rows, group_summary (groups with factor names and row counts)."""
    state_hier = state.get("hier") or state.get("hierarchies")
    state_groups = state.get("groups") or {}
    state_factors = state.get("factors") or {}
    total_rows, row_to_nodes = _total_rows_and_row_to_nodes(state_hier)
    hierarchies = (state_hier or {}).get("hierarchies") or []
    hier_axes = []
    for h in hierarchies:
        _, _, node_to_desc = _build_hierarchy_axis(h)
        hier_axes.append((h["id"], node_to_desc))
    standard = state_groups.get("standardGroup") or {}
    groups_list = state_groups.get("groups") or []
    group_names = ["Standard (uncovered)"] + [g.get("name") or f"Group {i+1}" for i, g in enumerate(groups_list)]
    group_row_counts = [0] * len(group_names)
    for row_nodes in row_to_nodes:
        hierarchy_ids = [h["id"] for h in hierarchies]
        applicable = _groups_apply_to_row(row_nodes, standard, groups_list, hier_axes, hierarchy_ids)
        for gi in applicable:
            if 0 <= gi < len(group_row_counts):
                group_row_counts[gi] += 1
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
        "total_rows": total_rows,
        "group_summary": summary,
    }


def _build_full_dataframe(
    state: Dict,
    max_rows: Optional[int] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Build flat table: one row per hierarchy object, columns = date, id (object index), hier_* node ids, factor outputs. Returns (df, error)."""
    state_hier = state.get("hier") or state.get("hierarchies")
    state_groups = state.get("groups") or {}
    state_factors = state.get("factors") or {}
    date_left, date_right, date_freq = _get_date_range(state_factors)
    total_rows, row_to_nodes = _total_rows_and_row_to_nodes(state_hier)
    hierarchies = (state_hier or {}).get("hierarchies") or []
    hier_axes = []
    for h in hierarchies:
        _, _, node_to_desc = _build_hierarchy_axis(h)
        hier_axes.append((h["id"], node_to_desc))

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
        for hier_id, node_id in row_nodes.items():
            df_one[f"hier_{hier_id}"] = node_id
        all_dfs.append(df_one)
    if not all_dfs:
        return None, "No rows generated (add factors to standard group or groups)"
    df = pd.concat(all_dfs, ignore_index=True)
    return df, None


def export_preview(state: Dict, max_preview_rows: int = 5) -> Dict[str, Any]:
    """Return stats + small preview table (first max_preview_rows hierarchy objects, each with full date range)."""
    stats = export_stats(state)
    df, err = _build_full_dataframe(state, max_rows=max_preview_rows)
    if err:
        stats["error"] = err
        stats["preview_rows"] = []
        return stats
    # Limit preview: first max_preview_rows objects, 3 date points per object
    if len(df) > 0:
        preview_ids = df["id"].unique()[:max_preview_rows]
        parts = []
        for rid in preview_ids:
            part = df[df["id"] == rid]
            n_show = min(3, len(part))
            if n_show < len(part):
                step = max(1, len(part) // n_show)
                part = part.iloc[::step].head(n_show)
            parts.append(part)
        preview_df = pd.concat(parts, ignore_index=True) if parts else df.head(0)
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


@app.route("/api/compute", methods=["POST"])
def api_compute():
    data = request.get_json() or {}
    factors_spec = data.get("factors", [])
    date_left = data.get("date_left", "2022-01-01")
    date_right = data.get("date_right", "2023-01-01")
    date_freq = data.get("date_freq", "W-MON")
    result = compute_series(factors_spec, date_left, date_right, date_freq)
    return jsonify(result)


@app.route("/api/state/<workspace_id>", methods=["GET", "HEAD"])
def api_get_state(workspace_id: str):
    conn = _get_db_connection()
    try:
        cur = conn.execute("SELECT state FROM workspaces WHERE id = ?", (workspace_id,))
        row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        # No state yet for this workspace
        return jsonify({"state": None})

    raw_state = row["state"]
    try:
        state = json.loads(raw_state)
    except Exception:
        state = None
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


@app.route("/api/export/stats", methods=["POST"])
def api_export_stats():
    """Return total_rows and group_summary from current state."""
    data = request.get_json() or {}
    state = data.get("state") or data
    try:
        result = export_stats(state)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e), "total_rows": 0, "group_summary": []}), 400


@app.route("/api/export/preview", methods=["POST"])
def api_export_preview():
    """Return stats + preview table (few rows, few date points)."""
    data = request.get_json() or {}
    state = data.get("state") or data
    max_rows = min(int(data.get("max_preview_rows", 5)), 20)
    try:
        result = export_preview(state, max_preview_rows=max_rows)
        # Convert non-JSON-serializable types in preview_rows
        if result.get("preview_rows"):
            for r in result["preview_rows"]:
                for k, v in list(r.items()):
                    if hasattr(v, "isoformat"):
                        r[k] = v.isoformat() if v else None
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e), "total_rows": 0, "group_summary": [], "preview_rows": [], "preview_columns": []}), 400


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
    return send_from_directory(".", "factor_constructor.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=True)
