"""Gephi dynamic export with ISO 8601 TimeInterval."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

ISO_YEAR_RE = re.compile(r"^\d{4}$")

GEPHI_NODE_COLUMNS = ("Id", "Label", "TimeInterval", "ModularityClass")


def format_time_interval(year: int) -> str:
    s = str(int(year))
    if not ISO_YEAR_RE.match(s):
        raise ValueError(f"TimeInterval must be ISO year YYYY, got {s!r}")
    return s


def validate_time_interval(series: pd.Series) -> None:
    bad = series[~series.astype(str).str.match(ISO_YEAR_RE)]
    if len(bad):
        raise ValueError(f"Non ISO-8601 TimeInterval values: {bad.head().tolist()}")


def gephi_config(config: dict[str, Any]) -> dict[str, Any]:
    return dict(config.get("graphs", {}).get("gephi", {}))


def build_gephi_edge_tables(
    df: pd.DataFrame,
    years: list[int],
    *,
    vote_min_quantile: float = 0.5,
    min_trade_weight: float = 0.0,
    vote_weight_col: str = "vote_align",
    political_col: str = "vote_align",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Edge lists aligned with analysis graphs (Louvain input), not the full dyad panel.
    """
    from src.eda.graph_topology import build_trade_digraph, build_vote_graph, prepare_work_df

    work = prepare_work_df(df, political_col=political_col)
    wtn_rows: list[dict[str, Any]] = []
    vote_rows: list[dict[str, Any]] = []
    for year in years:
        ti = format_time_interval(year)
        Gd = build_trade_digraph(work, year)
        for u, v, data in Gd.edges(data=True):
            w = float(data.get("weight", 0.0))
            if w < min_trade_weight:
                continue
            wtn_rows.append(
                {
                    "Source": u,
                    "Target": v,
                    "Weight": w,
                    "TimeInterval": ti,
                    "year": year,
                }
            )
        Gv = build_vote_graph(
            work, year, min_quantile=vote_min_quantile, weight_col=vote_weight_col
        )
        for u, v, data in Gv.edges(data=True):
            vote_rows.append(
                {
                    "Source": u,
                    "Target": v,
                    "Weight": float(data.get("weight", 0.0)),
                    "TimeInterval": ti,
                    "year": year,
                }
            )
    return pd.DataFrame(wtn_rows), pd.DataFrame(vote_rows)


def prepare_gephi_node_tables(
    partitions: pd.DataFrame,
    unga: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Node tables for trade vs vote Gephi imports (ModularityClass = Louvain on that network)."""
    base = partitions.copy()
    if unga is not None and "ideal_point_fp" in unga.columns:
        base = base.merge(
            unga[["iso3", "year", "ideal_point_fp"]],
            on=["iso3", "year"],
            how="left",
        )
    shared = ["iso3", "year", "Q_wtn", "Q_vote", "ideal_point_fp"]
    shared = [c for c in shared if c in base.columns]
    wtn = base[shared + ["C_trade", "C_vote"]].copy()
    wtn = wtn.rename(columns={"C_trade": "ModularityClass", "C_vote": "VoteCommunity"})
    vote = base[shared + ["C_trade", "C_vote"]].copy()
    vote = vote.rename(columns={"C_vote": "ModularityClass", "C_trade": "TradeCommunity"})
    return wtn, vote


def _finalize_gephi_nodes(
    nodes: pd.DataFrame,
    name_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    from src.visualization.gephi_country_names import apply_country_names_to_nodes

    nodes_out = nodes.copy()
    if "iso3" not in nodes_out.columns:
        id_col = "Id" if "Id" in nodes_out.columns else None
        if id_col:
            nodes_out["iso3"] = nodes_out[id_col].astype(str)
    if "TimeInterval" not in nodes_out.columns and "year" in nodes_out.columns:
        nodes_out["TimeInterval"] = nodes_out["year"].apply(format_time_interval)
    if "louvain_community" in nodes_out.columns:
        if "ModularityClass" not in nodes_out.columns:
            nodes_out = nodes_out.rename(columns={"louvain_community": "ModularityClass"})
        else:
            nodes_out = nodes_out.drop(columns=["louvain_community"])
    if "TimeInterval" in nodes_out.columns:
        validate_time_interval(nodes_out["TimeInterval"])
    if name_map:
        nodes_out = apply_country_names_to_nodes(nodes_out, name_map)
    else:
        id_col = "iso3" if "iso3" in nodes_out.columns else "Id"
        nodes_out = nodes_out.rename(columns={id_col: "Id"})
        nodes_out["Label"] = nodes_out["Id"].astype(str)
    if "year" in nodes_out.columns:
        nodes_out = nodes_out.drop(columns=["year"])
    return nodes_out


def _finalize_gephi_edges(
    edges: pd.DataFrame,
    name_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    from src.visualization.gephi_country_names import apply_country_names_to_edges

    edges_out = edges.copy()
    if name_map:
        edges_out = apply_country_names_to_edges(edges_out, name_map)
    return edges_out


def export_gephi_dynamic(
    node_wtn: pd.DataFrame,
    edge_wtn: pd.DataFrame,
    node_vote: pd.DataFrame,
    edge_vote: pd.DataFrame,
    output_dir: Path,
    *,
    name_map: dict[str, str] | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, nodes, edges, edge_type in [
        ("wtn", node_wtn, edge_wtn, "Directed"),
        ("un_vote", node_vote, edge_vote, "Undirected"),
    ]:
        if nodes.empty and edges.empty:
            continue
        npath = output_dir / f"{name}_nodes.csv"
        epath = output_dir / f"{name}_edges.csv"
        nodes_out = _finalize_gephi_nodes(nodes, name_map)
        nodes_out.to_csv(npath, index=False)
        if not edges.empty:
            edges_out = edges.copy()
            edges_out["Type"] = edge_type
            if "TimeInterval" not in edges_out.columns:
                edges_out["TimeInterval"] = edges_out["year"].apply(format_time_interval)
            validate_time_interval(edges_out["TimeInterval"])
            edges_out = _finalize_gephi_edges(edges_out, name_map)
            edges_out.to_csv(epath, index=False)
        else:
            pd.DataFrame(columns=["Source", "Target", "Weight", "TimeInterval", "Type"]).to_csv(epath, index=False)
        paths[f"{name}_nodes"] = npath
        paths[f"{name}_edges"] = epath
    return paths


def export_gephi_snapshot(
    year: int,
    node_wtn: pd.DataFrame,
    edge_wtn: pd.DataFrame,
    node_vote: pd.DataFrame,
    edge_vote: pd.DataFrame,
    output_dir: Path,
    *,
    name_map: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Single-calendar-year CSVs (no timeline) for straightforward Gephi Spreadsheet import."""
    y = int(year)
    snap_dir = output_dir / f"snapshot_{y}"
    snap_dir.mkdir(parents=True, exist_ok=True)
    ti = format_time_interval(y)

    def _slice_nodes(nodes: pd.DataFrame) -> pd.DataFrame:
        sub = nodes[nodes["year"] == y].copy()
        out = _finalize_gephi_nodes(sub, name_map)
        return out.drop(columns=["TimeInterval"], errors="ignore")

    def _slice_edges(edges: pd.DataFrame, edge_type: str) -> pd.DataFrame:
        sub = edges[edges["year"] == y].copy()
        if sub.empty:
            return pd.DataFrame(columns=["Source", "Target", "Weight", "Type"])
        out = sub.drop(columns=["TimeInterval", "year"], errors="ignore")
        out["Type"] = edge_type
        out = _finalize_gephi_edges(out, name_map)
        return out

    paths: dict[str, Path] = {}
    nw = _slice_nodes(node_wtn)
    nv = _slice_nodes(node_vote)
    ew = _slice_edges(edge_wtn, "Directed")
    ev = _slice_edges(edge_vote, "Undirected")
    paths["wtn_nodes"] = snap_dir / "wtn_nodes.csv"
    paths["wtn_edges"] = snap_dir / "wtn_edges.csv"
    paths["un_vote_nodes"] = snap_dir / "un_vote_nodes.csv"
    paths["un_vote_edges"] = snap_dir / "un_vote_edges.csv"
    nw.to_csv(paths["wtn_nodes"], index=False)
    ew.to_csv(paths["wtn_edges"], index=False)
    nv.to_csv(paths["un_vote_nodes"], index=False)
    ev.to_csv(paths["un_vote_edges"], index=False)
    (snap_dir / "year.txt").write_text(ti + "\n", encoding="utf-8")
    return paths


def export_gexf_snapshot(
    year: int,
    work_df: pd.DataFrame,
    node_wtn: pd.DataFrame,
    node_vote: pd.DataFrame,
    output_dir: Path,
    *,
    vote_min_quantile: float = 0.5,
    vote_weight_col: str = "vote_align",
    political_col: str = "vote_align",
    name_map: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Write .gexf files Gephi can open directly (File → Open)."""
    from src.eda.graph_topology import build_trade_digraph, build_vote_graph, prepare_work_df
    from src.visualization.gephi_country_names import relabel_networkx_graph

    y = int(year)
    work = prepare_work_df(work_df, political_col=political_col)
    snap_dir = output_dir / f"snapshot_{y}"
    snap_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    Gd = build_trade_digraph(work, y)
    nw = node_wtn[node_wtn["year"] == y].set_index("iso3")
    for n in Gd.nodes():
        if n in nw.index:
            row = nw.loc[n]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            for col in ("ModularityClass", "VoteCommunity", "Q_wtn", "Q_vote", "ideal_point_fp"):
                if col in nw.columns and col in row.index and pd.notna(row[col]):
                    Gd.nodes[n][col] = row[col]
    if name_map:
        Gd = relabel_networkx_graph(Gd, name_map)
    pw = snap_dir / "wtn.gexf"
    nx.write_gexf(Gd, pw)
    paths["wtn_gexf"] = pw

    Gv = build_vote_graph(
        work, y, min_quantile=vote_min_quantile, weight_col=vote_weight_col
    )
    nv = node_vote[node_vote["year"] == y].set_index("iso3")
    for n in Gv.nodes():
        if n in nv.index:
            row = nv.loc[n]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            for col in ("ModularityClass", "TradeCommunity", "Q_wtn", "Q_vote", "ideal_point_fp"):
                if col in nv.columns and col in row.index and pd.notna(row[col]):
                    Gv.nodes[n][col] = row[col]
    if name_map:
        Gv = relabel_networkx_graph(Gv, name_map)
    pv = snap_dir / "un_vote.gexf"
    nx.write_gexf(Gv, pv)
    paths["un_vote_gexf"] = pv
    return paths


def export_gexf_temporal(
    node_wtn: pd.DataFrame,
    edge_wtn: pd.DataFrame,
    node_vote: pd.DataFrame,
    edge_vote: pd.DataFrame,
    output_dir: Path,
    *,
    year_start: int,
    year_end: int,
    name_map: dict[str, str],
) -> dict[str, Path]:
    from src.visualization.gexf_temporal import write_gexf_temporal

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    specs = [
        ("wtn_temporal.gexf", node_wtn, edge_wtn, True, "UNTradeNet world trade network"),
        ("un_vote_temporal.gexf", node_vote, edge_vote, False, "UNTradeNet UN vote similarity network"),
    ]
    for filename, nodes, edges, directed, label in specs:
        if nodes.empty and edges.empty:
            continue
        out = output_dir / filename
        write_gexf_temporal(
            out,
            nodes,
            edges,
            directed=directed,
            graph_label=label,
            year_start=year_start,
            year_end=year_end,
            name_map=name_map,
        )
        key = "wtn_temporal_gexf" if filename.startswith("wtn") else "un_vote_temporal_gexf"
        paths[key] = out
    return paths


def write_gephi_readme(
    output_dir: Path,
    *,
    vote_min_quantile: float = 0.9,
    vote_weight_col: str = "agree_fp",
    year_start: int = 2012,
    year_end: int = 2024,
) -> Path:
    pct = int(round(vote_min_quantile * 100)) if vote_min_quantile > 0 else 0
    vote_edge_line = (
        f"Vote edges include **all** non-null dyadic `{vote_weight_col}` values (full graph)."
        if vote_min_quantile <= 0.0
        else f"Vote edges keep dyads with `{vote_weight_col}` at or above the **{pct}th percentile** "
        f"(same rule as Louvain on the vote graph)."
    )
    text = f"""# Gephi import guide (UNTradeNet)

## Files

| File | Network | Gephi edge type |
|------|---------|-----------------|
| `wtn_nodes.csv` / `wtn_edges.csv` | World Trade Network | **Directed** |
| `un_vote_nodes.csv` / `un_vote_edges.csv` | UN vote similarity | **Undirected** |

Dynamic exports include **`TimeInterval`** (ISO year `YYYY`) on every row. Use Gephi's **Timeline** after import.

**Node and edge ids** use **full country names** (BACI `country_name`). The node column / attribute **`iso3`** links back to the analysis pipeline.

**Easiest start:** open `snapshot_YYYY/wtn.gexf` or `snapshot_YYYY/un_vote.gexf` in Gephi (double-click or File → Open).

**Timeline (all years):** open `wtn_temporal.gexf` or `un_vote_temporal.gexf` (GEXF dynamic mode, integer years).

## Option A — Open a snapshot (.gexf)

1. Gephi → **File → Open** → `snapshot_2024/wtn.gexf` (or `un_vote.gexf`).
2. **Appearance → Nodes → Partition** → color by `ModularityClass`.
3. **Appearance → Edges → Ranking** → size by `Weight`.

## Option B — Spreadsheet import (one year, no timeline)

1. **File → Import spreadsheet** → `snapshot_2024/wtn_edges.csv`.
2. Import as **Directed**, map **Source**, **Target**, **Weight**.
3. **File → Import spreadsheet** → `snapshot_2024/wtn_nodes.csv` as **Nodes table**, map **Id** = Id, join on Id.
4. Repeat for `un_vote_*` with **Undirected** edges.

## Option C — Dynamic panel (CSV, all thesis years)

1. Import `wtn_edges.csv` (Directed, Weight, enable **TimeInterval** as time column if prompted).
2. Import `wtn_nodes.csv` (Id, TimeInterval).
3. Open the **Timeline** window and enable playback between {year_start}–{year_end}.

## Option D — Temporal `.gexf` (recommended Timeline)

1. **File → Open** → `wtn_temporal.gexf` or `un_vote_temporal.gexf`.
2. Enable the **Timeline**; time range uses integer years `{year_start}`–`{year_end}`.
3. **Appearance → Nodes → Partition** → `ModularityClass`; **Edges → Ranking** → dynamic `weight`.

{vote_edge_line}

## Node attributes

- **ModularityClass** — Louvain community on that network (trade or vote).
- **TradeCommunity** / **VoteCommunity** — community on the *other* network (for comparison).
- **ideal_point_fp** — UNGA ideal point (when merged from partitions export).
- **Q_wtn**, **Q_vote** — modularity quality for that year's Louvain run.
- **iso3** — ISO 3166-1 alpha-3 code (nodes only).

Regenerate: `python scripts/export_gephi.py`
"""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "GEPHI_IMPORT.md"
    path.write_text(text, encoding="utf-8")
    return path


def mirror_gephi_tree(source_dir: Path, dest_dir: Path) -> None:
    if dest_dir.resolve() == source_dir.resolve():
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    for item in source_dir.iterdir():
        target = dest_dir / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def louvain_partitions_to_frame(
    wtn_parts: dict[int, dict[Any, int]],
    vote_parts: dict[int, dict[Any, int]],
    louvain_q: pd.DataFrame,
) -> pd.DataFrame:
    q_w = louvain_q.set_index("year")["Q_wtn"].to_dict() if "Q_wtn" in louvain_q.columns else {}
    q_v = louvain_q.set_index("year")["Q_vote"].to_dict() if "Q_vote" in louvain_q.columns else {}
    rows: list[dict[str, Any]] = []
    for year in wtn_parts:
        for iso, c_trade in wtn_parts[year].items():
            rows.append(
                {
                    "iso3": iso,
                    "year": year,
                    "C_trade": c_trade,
                    "C_vote": vote_parts.get(year, {}).get(iso),
                    "Q_wtn": q_w.get(year),
                    "Q_vote": q_v.get(year),
                }
            )
    return pd.DataFrame(rows)


def run_gephi_export(
    config: dict[str, Any],
    *,
    partitions_filename: str | None = None,
    partitions: pd.DataFrame | None = None,
    years: list[int] | None = None,
) -> dict[str, Path]:
    from src.data.io_utils import (
        inference_year_bounds,
        political_column,
        project_root,
        resolve_path,
        vote_graph_weight_col,
        vote_min_quantile,
        vote_topology_suffix,
    )
    from src.features.weights import enrich_master_features

    gc = gephi_config(config)
    root = project_root(config)
    processed = resolve_path(config, "processed")
    interim = resolve_path(config, "interim")
    out_dir = root / gc.get("output_dir", "data/processed/gephi")
    reports_dir = gc.get("reports_dir")
    mirror = root / reports_dir if reports_dir else None

    if partitions_filename is None:
        suffix = vote_topology_suffix(vote_min_quantile(config))
        partitions_filename = f"partitions_trade_vote_primary_{suffix}.parquet"

    parts_path = processed / partitions_filename
    if partitions is None:
        if not parts_path.is_file():
            raise FileNotFoundError(parts_path)
        parts = pd.read_parquet(parts_path)
    else:
        parts = partitions.copy()
    y0, y1 = inference_year_bounds(config)
    if years is None:
        years = sorted(int(y) for y in parts["year"].unique() if y0 <= y <= y1)

    vote_q = vote_min_quantile(config)
    vote_wcol = vote_graph_weight_col(config)
    pol_col = political_column(config)
    min_w = float(gc.get("min_trade_weight", 0.0))
    snapshot_years = [int(y) for y in gc.get("snapshot_years", [years[0], years[len(years) // 2], years[-1]])]
    write_gexf = bool(gc.get("include_gexf", True))
    write_temporal_gexf = bool(gc.get("include_temporal_gexf", True))

    from src.visualization.gephi_country_names import load_iso3_to_country_name

    name_map = load_iso3_to_country_name(config)

    master = enrich_master_features(pd.read_parquet(interim / "master_dyad_year.parquet"))
    unga_path = interim / "unga_country_year.parquet"
    unga = pd.read_parquet(unga_path) if unga_path.is_file() else None

    node_wtn, node_vote = prepare_gephi_node_tables(parts, unga)
    edge_wtn, edge_vote = build_gephi_edge_tables(
        master,
        years,
        vote_min_quantile=vote_q,
        min_trade_weight=min_w,
        vote_weight_col=vote_wcol,
        political_col=pol_col,
    )

    paths = export_gephi_dynamic(
        node_wtn, edge_wtn, node_vote, edge_vote, out_dir, name_map=name_map
    )
    paths["readme"] = write_gephi_readme(
        out_dir,
        vote_min_quantile=vote_q,
        vote_weight_col=vote_wcol,
        year_start=years[0],
        year_end=years[-1],
    )

    if write_temporal_gexf:
        temporal = export_gexf_temporal(
            node_wtn,
            edge_wtn,
            node_vote,
            edge_vote,
            out_dir,
            year_start=years[0],
            year_end=years[-1],
            name_map=name_map,
        )
        paths.update(temporal)

    for y in snapshot_years:
        if y not in years:
            continue
        snap = export_gephi_snapshot(
            y, node_wtn, edge_wtn, node_vote, edge_vote, out_dir, name_map=name_map
        )
        paths.update({f"snapshot_{y}_{k}": v for k, v in snap.items()})
        if write_gexf:
            gexf = export_gexf_snapshot(
                y,
                master,
                node_wtn,
                node_vote,
                out_dir,
                vote_min_quantile=vote_q,
                vote_weight_col=vote_wcol,
                political_col=pol_col,
                name_map=name_map,
            )
            paths.update({f"snapshot_{y}_{k}": v for k, v in gexf.items()})

    if mirror:
        mirror_gephi_tree(out_dir, mirror)
        paths["reports_mirror"] = mirror

    return paths


def build_gephi_node_tables(node_wtn: pd.DataFrame, node_vote: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Legacy helper: ensure TimeInterval + ModularityClass from EDA centrality tables."""
    wtn = node_wtn.copy()
    vote = node_vote.copy()
    wtn["TimeInterval"] = wtn["year"].apply(format_time_interval)
    vote["TimeInterval"] = vote["year"].apply(format_time_interval)
    if "louvain_community" in wtn.columns and "ModularityClass" not in wtn.columns:
        wtn = wtn.rename(columns={"louvain_community": "ModularityClass"})
    if "louvain_community" in vote.columns and "ModularityClass" not in vote.columns:
        vote = vote.rename(columns={"louvain_community": "ModularityClass"})
    return wtn, vote
