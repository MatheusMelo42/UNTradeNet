"""Leiden partitions, temporal NMI, core-periphery, per-year crosstabs."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

import igraph as ig
import leidenalg

from src.eda.graph_topology import (
    build_trade_digraph,
    build_trade_symmetrized_graph,
    build_vote_graph,
    gini_coefficient,
    prepare_work_df,
)
def _to_igraph(G: nx.Graph) -> tuple[ig.Graph, list[Any]]:
    nodes = list(G.nodes())
    pos = {n: i for i, n in enumerate(nodes)}
    edges = [(pos[u], pos[v], float(d.get("weight", 1.0))) for u, v, d in G.edges(data=True) if u != v]
    edges = [e for e in edges if e[2] > 0]
    H = ig.Graph(n=len(nodes), edges=[e[:2] for e in edges], edge_attrs={"weight": [e[2] for e in edges]})
    return H, nodes


def leiden_partition(
    G: nx.Graph,
    *,
    random_state: int = 42,
    resolution: float = 1.0,
    n_runs: int = 20,
) -> tuple[dict[Any, int], float]:
    """Leiden algorithm (Traag, Waltman and van Eck 2019) for modularity with a resolution parameter.

    Each run repeats the algorithm until the partition no longer changes. Of `n_runs` runs with different
    seeds the one with the highest quality is kept. Returns (country -> community, modularity at resolution 1).
    """
    if G.number_of_nodes() == 0:
        return {}, float("nan")
    H, nodes = _to_igraph(G)
    runs = [
        leidenalg.find_partition(
            H,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=resolution,
            n_iterations=-1,
            seed=random_state + r,
        )
        for r in range(n_runs)
    ]
    best = max(runs, key=lambda p: p.quality())
    mod = H.modularity(best.membership, weights="weight") if H.ecount() else float("nan")
    return dict(zip(nodes, best.membership)), float(mod)


def partitions_by_year(
    df: pd.DataFrame,
    years: list[int],
    *,
    random_state: int = 42,
    resolution: float = 1.0,
    vote_min_quantile: float = 0.5,
    vote_weight_col: str = "vote_align",
    political_col: str = "vote_align",
) -> tuple[dict[int, dict], dict[int, dict], pd.DataFrame]:
    """Returns (wtn_sym_partitions, vote_partitions, leiden_q_df)."""
    work = prepare_work_df(df, political_col=political_col)
    wtn_parts: dict[int, dict] = {}
    vote_parts: dict[int, dict] = {}
    rows = []
    for year in years:
        Gu_wtn = build_trade_symmetrized_graph(work, year)
        pw, Qw = leiden_partition(Gu_wtn, random_state=random_state, resolution=resolution)
        wtn_parts[year] = pw
        Gu_v = build_vote_graph(
            work, year, min_quantile=vote_min_quantile, weight_col=vote_weight_col
        )
        pv, Qv = leiden_partition(Gu_v, random_state=random_state, resolution=resolution)
        vote_parts[year] = pv
        rows.append(
            {
                "year": year,
                "Q_wtn": Qw,
                "Q_un_primary": Qv,
                "n_comm_wtn": len(set(pw.values())) if pw else 0,
                "n_comm_un": len(set(pv.values())) if pv else 0,
            }
        )
    return wtn_parts, vote_parts, pd.DataFrame(rows)


def leiden_resolution_sensitivity(
    df: pd.DataFrame,
    years: list[int],
    resolutions: list[float],
    cross_taus: list[int],
    *,
    random_state: int = 42,
    vote_min_quantile: float = 0.5,
    vote_weight_col: str = "vote_align",
    political_col: str = "vote_align",
    bidirectional: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sweep Leiden resolution; return (cross_nmi_detail, summary_by_resolution).

    Cross-network NMI uses the primary lead-lag spec (trade at t vs vote at t−τ).
    Summary also reports same-year trade–vote congruence NMI for comparison.
    """
    from src.models.congruence import congruence_by_year

    cross_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    for res in resolutions:
        wtn_parts, vote_parts, q_df = partitions_by_year(
            df,
            years,
            random_state=random_state,
            resolution=float(res),
            vote_min_quantile=vote_min_quantile,
            vote_weight_col=vote_weight_col,
            political_col=political_col,
        )
        cross = temporal_nmi_cross_network(
            wtn_parts, vote_parts, years, cross_taus, bidirectional=bidirectional
        )
        cross["leiden_resolution"] = float(res)
        cross_frames.append(cross)

        congruence = congruence_by_year(wtn_parts, vote_parts, years)
        cross_valid = cross["nmi"].dropna()
        summary_rows.append(
            {
                "leiden_resolution": float(res),
                "mean_cross_nmi": float(cross_valid.mean()) if len(cross_valid) else float("nan"),
                "std_cross_nmi": float(cross_valid.std()) if len(cross_valid) > 1 else float("nan"),
                "n_cross_obs": int(len(cross_valid)),
                "mean_congruence_nmi": float(congruence["nmi_trade_vote"].mean()),
                "std_congruence_nmi": float(congruence["nmi_trade_vote"].std()),
                "mean_n_comm_wtn": float(q_df["n_comm_wtn"].mean()),
                "mean_n_comm_un": float(q_df["n_comm_un"].mean()),
                "mean_Q_wtn": float(q_df["Q_wtn"].mean()),
                "mean_Q_un": float(q_df["Q_un_primary"].mean()),
            }
        )
    detail = pd.concat(cross_frames, ignore_index=True) if cross_frames else pd.DataFrame()
    summary = pd.DataFrame(summary_rows)
    return detail, summary


def _labels_on_intersection(p1: dict, p2: dict) -> tuple[list[int], list[int]] | None:
    nodes = sorted(set(p1.keys()) & set(p2.keys()))
    if len(nodes) < 2:
        return None
    return [p1[n] for n in nodes], [p2[n] for n in nodes]


def temporal_nmi_same_network(
    partitions: dict[int, dict[Any, int]],
    years: list[int],
    taus: list[int],
    network_type: str,
) -> pd.DataFrame:
    rows = []
    for year in years:
        for tau in taus:
            prev = year - tau
            if prev not in partitions:
                continue
            matched = _labels_on_intersection(partitions[year], partitions[prev])
            if matched is None:
                nmi = float("nan")
                n_nodes = 0
            else:
                a, b = matched
                nmi = float(normalized_mutual_info_score(a, b))
                n_nodes = len(a)
            rows.append(
                {
                    "network_type": network_type,
                    "year": year,
                    "tau": tau,
                    "nmi": nmi,
                    "n_nodes_matched": n_nodes,
                }
            )
    return pd.DataFrame(rows)


def temporal_nmi_cross_network(
    wtn_parts: dict[int, dict[Any, int]],
    vote_parts: dict[int, dict[Any, int]],
    years: list[int],
    taus: list[int],
    *,
    bidirectional: bool = False,
) -> pd.DataFrame:
    """
    Cross-network lead-lag NMI (robustness): compare partitions across network types and time.

    Primary spec: NMI(trade partition at t, vote partition at t-τ).
    Optional reverse: NMI(vote partition at t, trade partition at t-τ) when bidirectional=True.
    """
    rows: list[dict[str, Any]] = []
    for year in years:
        for tau in taus:
            prev = year - tau
            if year not in wtn_parts or prev not in vote_parts:
                continue
            matched = _labels_on_intersection(wtn_parts[year], vote_parts[prev])
            if matched is None:
                nmi = float("nan")
                n_nodes = 0
            else:
                a, b = matched
                nmi = float(normalized_mutual_info_score(a, b))
                n_nodes = len(a)
            rows.append(
                {
                    "year": year,
                    "tau": tau,
                    "lag_spec": "trade_t_vote_t_minus_tau",
                    "nmi": nmi,
                    "n_nodes_matched": n_nodes,
                }
            )
            if bidirectional:
                if year not in vote_parts or prev not in wtn_parts:
                    continue
                matched_r = _labels_on_intersection(vote_parts[year], wtn_parts[prev])
                if matched_r is None:
                    nmi_r = float("nan")
                    n_nodes_r = 0
                else:
                    ar, br = matched_r
                    nmi_r = float(normalized_mutual_info_score(ar, br))
                    n_nodes_r = len(ar)
                rows.append(
                    {
                        "year": year,
                        "tau": tau,
                        "lag_spec": "vote_t_trade_t_minus_tau",
                        "nmi": nmi_r,
                        "n_nodes_matched": n_nodes_r,
                    }
                )
    return pd.DataFrame(rows)


def core_periphery_labels(Gd: nx.DiGraph, quantile: float = 0.75) -> pd.Series:
    out_s = {n: Gd.out_degree(n, weight="weight") for n in Gd.nodes()}
    if not out_s:
        return pd.Series(dtype=str)
    thresh = float(np.quantile(list(out_s.values()), quantile))
    return pd.Series({n: "core" if out_s[n] >= thresh else "periphery" for n in out_s})


def core_periphery_coefficient(Gd: nx.DiGraph, core_labels: pd.Series) -> float:
    """Share of total edge weight on core-core dyads (Borgatti-Everett style shortcut)."""
    total = 0.0
    core_core = 0.0
    for u, v, d in Gd.edges(data=True):
        w = float(d.get("weight", 0))
        total += w
        if core_labels.get(u) == "core" and core_labels.get(v) == "core":
            core_core += w
    return core_core / total if total > 0 else float("nan")


def nmi_core_vs_periphery(
    partitions: dict[int, dict[Any, int]],
    df: pd.DataFrame,
    years: list[int],
    *,
    core_quantile: float = 0.75,
) -> pd.DataFrame:
    rows = []
    sorted_years = sorted(years)
    for i in range(1, len(sorted_years)):
        y_prev, y_cur = sorted_years[i - 1], sorted_years[i]
        if y_prev not in partitions or y_cur not in partitions:
            continue
        G_prev = build_trade_digraph(prepare_work_df(df), y_prev)
        G_cur = build_trade_digraph(prepare_work_df(df), y_cur)
        lab_prev = core_periphery_labels(G_prev, core_quantile)
        lab_cur = core_periphery_labels(G_cur, core_quantile)
        for group in ("core", "periphery"):
            nodes = [n for n in lab_cur.index if lab_cur[n] == group and n in partitions[y_prev] and n in partitions[y_cur]]
            if len(nodes) < 2:
                nmi = float("nan")
            else:
                a = [partitions[y_prev][n] for n in nodes]
                b = [partitions[y_cur][n] for n in nodes]
                nmi = float(normalized_mutual_info_score(a, b))
            rows.append(
                {
                    "year": y_cur,
                    "tau": 1,
                    "group": group,
                    "nmi": nmi,
                    "n_nodes": len(nodes),
                }
            )
    return pd.DataFrame(rows)


def _ideal_point_tercile(unga_year: pd.DataFrame) -> pd.Series:
    s = unga_year.set_index("iso3")["ideal_point_fp"]
    try:
        bins = pd.qcut(s, q=3, labels=["low", "mid", "high"], duplicates="drop")
    except ValueError:
        bins = pd.Series(index=s.index, dtype=str)
    return bins.astype(str)


def community_crosstabs_for_year(
    node_wtn: pd.DataFrame,
    node_vote: pd.DataFrame,
    unga_year: pd.DataFrame,
    year: int,
) -> dict[str, pd.DataFrame]:
    wtn = node_wtn[node_wtn["year"] == year].copy()
    vote = node_vote[node_vote["year"] == year].copy()
    merged = wtn.merge(vote, on=["iso3", "year"], suffixes=("_wtn", "_un"))
    terc = _ideal_point_tercile(unga_year)
    merged["ideal_point_bin"] = merged["iso3"].map(terc.to_dict())
    out: dict[str, pd.DataFrame] = {}
    if "leiden_community_wtn" in merged.columns and merged["ideal_point_bin"].notna().any():
        out["wtn_community_x_idealpoint"] = pd.crosstab(
            merged["leiden_community_wtn"],
            merged["ideal_point_bin"],
        )
    if "leiden_community_wtn" in merged.columns and "leiden_community_un" in merged.columns:
        out["wtn_community_x_un_community"] = pd.crosstab(
            merged["leiden_community_wtn"],
            merged["leiden_community_un"],
        )
    return out


def node_community_table(
    wtn_parts: dict[int, dict],
    vote_parts: dict[int, dict],
    unga: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for year in wtn_parts:
        uw = unga[unga["year"] == year].set_index("iso3")["ideal_point_fp"].to_dict()
        nodes = set(wtn_parts[year].keys()) | set(vote_parts.get(year, {}).keys())
        for iso in nodes:
            rows.append(
                {
                    "iso3": iso,
                    "year": year,
                    "comm_wtn": wtn_parts[year].get(iso),
                    "comm_un": vote_parts.get(year, {}).get(iso),
                    "ideal_point_fp": uw.get(iso),
                }
            )
    return pd.DataFrame(rows)
