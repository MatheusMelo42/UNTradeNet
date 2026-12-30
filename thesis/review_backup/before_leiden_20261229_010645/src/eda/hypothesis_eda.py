"""Preliminary hypothesis indicators (H1–H2) for EDA."""

from __future__ import annotations

import networkx as nx
import pandas as pd

from src.eda.graph_topology import (
    attach_ideal_points,
    build_trade_symmetrized_graph,
    prepare_work_df,
)


def h1_modularity_trend(louvain_q: pd.DataFrame, break_year: int = 2018) -> pd.DataFrame:
    q = louvain_q.copy()
    q["period"] = q["year"].apply(lambda y: "post_break" if y >= break_year else "pre_break")
    summary = q.groupby("period")["Q_wtn"].agg(["mean", "count", "min", "max"]).reset_index()
    if len(q) >= 2:
        slope = float(
            pd.Series(q["year"].values, dtype=float).corr(pd.Series(q["Q_wtn"].values, dtype=float))
        )
    else:
        slope = float("nan")
    summary["Q_wtn_year_correlation"] = slope
    return summary


def h2_political_homophily(
    df: pd.DataFrame,
    unga: pd.DataFrame,
    years: list[int],
) -> pd.DataFrame:
    work = prepare_work_df(df)
    rows = []
    for year in years:
        sub = work[work["year"] == year]
        Gu = build_trade_symmetrized_graph(work, year)
        uy = unga[unga["year"] == year]
        attach_ideal_points(Gu, uy)
        assort = float("nan")
        if Gu.number_of_edges() and any("ideal_point_fp" in Gu.nodes[n] for n in Gu.nodes()):
            try:
                assort = float(nx.attribute_assortativity_coefficient(Gu, "ideal_point_fp"))
            except (ZeroDivisionError, nx.NetworkXError):
                assort = float("nan")
        edge_pol = sub["pol_dist"].mean()
        baseline = sub["pol_dist"].mean()  # same on qap_ready; compare to all dyads in year from master
        all_dyads = df[df["year"] == year]["pol_dist"].dropna()
        baseline_all = all_dyads.mean() if len(all_dyads) else float("nan")
        rows.append(
            {
                "year": year,
                "ideal_point_assortativity_wtn_sym": assort,
                "mean_pol_dist_on_trade_edges": edge_pol,
                "mean_pol_dist_all_dyads_with_un": baseline_all,
                "pol_dist_gap_trade_vs_all": edge_pol - baseline_all if pd.notna(baseline_all) else float("nan"),
            }
        )
    return pd.DataFrame(rows)
