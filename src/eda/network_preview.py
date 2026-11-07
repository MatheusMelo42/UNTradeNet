"""NetworkX previews for trade and vote graphs (Phase 3 convention preview)."""

from __future__ import annotations

import pandas as pd

from src.data.io_utils import vote_edge_rule_label
from src.eda.community_stability import louvain_partition
from src.eda.graph_topology import (
    build_trade_digraph,
    build_trade_symmetrized_graph,
    build_vote_graph,
    trade_reciprocity_share,
)
from src.eda.samples import filter_qap_ready


def _trade_metrics_year(df: pd.DataFrame, year: int) -> dict:
    sub = df[df["year"] == year]
    Gd = build_trade_digraph(df, year)
    Gu = build_trade_symmetrized_graph(df, year)
    part, mod = louvain_partition(Gu)
    n_comm = len(set(part.values())) if part else 0
    in_strength = dict(Gd.in_degree(weight="weight"))
    out_strength = dict(Gd.out_degree(weight="weight"))
    return {
        "year": year,
        "n_nodes_trade": Gd.number_of_nodes(),
        "n_edges_trade_directed": Gd.number_of_edges(),
        "mean_out_strength": float(pd.Series(out_strength).mean()) if out_strength else float("nan"),
        "mean_in_strength": float(pd.Series(in_strength).mean()) if in_strength else float("nan"),
        "reciprocity_share": trade_reciprocity_share(sub, year),
        "trade_louvain_modularity": mod,
        "trade_n_communities": n_comm,
    }


def _vote_metrics_year(
    df: pd.DataFrame, year: int, *, min_quantile: float, weight_col: str = "vote_align"
) -> dict:
    Gu = build_vote_graph(df, year, min_quantile=min_quantile, weight_col=weight_col)
    rule = vote_edge_rule_label(min_quantile)
    if Gu.number_of_nodes() == 0:
        return {
            "year": year,
            "n_nodes_vote": 0,
            "n_edges_vote": 0,
            "vote_graph_density": float("nan"),
            "vote_louvain_modularity": float("nan"),
            "vote_n_communities": 0,
            "vote_edge_rule": rule,
        }
    n = Gu.number_of_nodes()
    possible = n * (n - 1) / 2 if n > 1 else 1
    density = Gu.number_of_edges() / possible if possible else float("nan")
    part, mod = louvain_partition(Gu)
    n_comm = len(set(part.values())) if part else 0
    return {
        "year": year,
        "n_nodes_vote": n,
        "n_edges_vote": Gu.number_of_edges(),
        "vote_graph_density": float(density),
        "vote_louvain_modularity": mod,
        "vote_n_communities": n_comm,
        "vote_edge_rule": rule,
    }


def network_summary_by_year(
    df: pd.DataFrame,
    *,
    vote_min_quantile_primary: float = 0.5,
    include_full_vote_metrics: bool = True,
    vote_weight_col: str = "vote_align",
    political_col: str = "vote_align",
) -> pd.DataFrame:
    """
    Per-year trade topology + Louvain preview; vote side reports primary quantile and/or full dyads.
    Primary vote metrics use column suffix ``_med`` (historical name).
    """
    try:
        work = filter_qap_ready(df, political_col=political_col)
    except KeyError:
        work = df.dropna(subset=["trade_weight", political_col])
    years = sorted(work["year"].unique())
    rows: list[dict] = []
    for year in years:
        base = _trade_metrics_year(work, int(year))
        if include_full_vote_metrics:
            vfull = _vote_metrics_year(work, int(year), min_quantile=0.0, weight_col=vote_weight_col)
            row = {**base, **{f"{k}_full": v for k, v in vfull.items() if k != "year"}}
        else:
            row = base
        vprimary = _vote_metrics_year(
            work, int(year), min_quantile=vote_min_quantile_primary, weight_col=vote_weight_col
        )
        row.update({f"{k}_med": v for k, v in vprimary.items() if k != "year"})
        rows.append(row)
    return pd.DataFrame(rows)


def top_trade_edges_for_plot(df: pd.DataFrame, year: int, n: int = 40) -> pd.DataFrame:
    sub = df[df["year"] == year].nlargest(n, "trade_weight")
    return sub[["iso3_exporter", "iso3_importer", "trade_weight", "exports_usd"]].copy()
