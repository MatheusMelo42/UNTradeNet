"""ISO3 → BACI country names for Gephi exports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data.io_utils import resolve_path


def _find_country_codes_csv(config: dict[str, Any]) -> Path:
    paths_cfg = config.get("paths", {})
    order = config.get("trade", {}).get("hs_revision_order", ["HS17", "HS22", "HS02"])
    for rev in order:
        key = f"raw_baci_{rev.lower()}"
        if key not in paths_cfg:
            continue
        baci_dir = resolve_path(config, key)
        code_files = list(baci_dir.glob("country_codes_*.csv"))
        if code_files:
            return code_files[0]
    if "raw_baci_trade_main" in paths_cfg:
        base = resolve_path(config, "raw_baci_trade_main")
        for baci_dir in sorted(base.glob("BACI_*")):
            if not baci_dir.is_dir():
                continue
            code_files = list(baci_dir.glob("country_codes_*.csv"))
            if code_files:
                return code_files[0]
    raise FileNotFoundError(
        "No country_codes_*.csv found under configured BACI paths (needed for Gephi country labels)."
    )


def load_iso3_to_country_name(config: dict[str, Any]) -> dict[str, str]:
    path = _find_country_codes_csv(config)
    codes = pd.read_csv(path, dtype={"country_code": int})
    if "country_iso3" not in codes.columns or "country_name" not in codes.columns:
        raise ValueError(f"Expected country_iso3 and country_name in {path}")
    sub = codes[["country_iso3", "country_name"]].dropna()
    sub = sub.drop_duplicates(subset=["country_iso3"], keep="first")
    return {str(row.country_iso3): str(row.country_name) for row in sub.itertuples(index=False)}


def country_display_name(iso3: str, name_map: dict[str, str]) -> str:
    iso = str(iso3).strip()
    return name_map.get(iso, iso)


def apply_country_names_to_nodes(nodes: pd.DataFrame, name_map: dict[str, str]) -> pd.DataFrame:
    if nodes.empty or not name_map:
        return nodes
    out = nodes.copy()
    if "iso3" not in out.columns:
        if "Id" in out.columns:
            out["iso3"] = out["Id"].astype(str)
        else:
            return out
    out["iso3"] = out["iso3"].astype(str)
    out["Id"] = out["iso3"].map(lambda x: country_display_name(x, name_map))
    out["Label"] = out["Id"]
    return out


def apply_country_names_to_edges(edges: pd.DataFrame, name_map: dict[str, str]) -> pd.DataFrame:
    if edges.empty or not name_map:
        return edges
    out = edges.copy()
    for col in ("Source", "Target"):
        if col in out.columns:
            out[col] = out[col].astype(str).map(lambda x: country_display_name(x, name_map))
    return out


def relabel_networkx_graph(G: Any, name_map: dict[str, str]) -> Any:
    """Relabel node ids to country names; preserve iso3 on each node."""
    import networkx as nx

    for n in G.nodes():
        G.nodes[n]["iso3"] = str(n)
    mapping = {n: country_display_name(str(n), name_map) for n in G.nodes()}
    return nx.relabel_nodes(G, mapping)
