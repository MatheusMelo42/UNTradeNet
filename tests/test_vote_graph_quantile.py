"""Vote graph edge sparsification by VoteAlign quantile."""

from __future__ import annotations

import pandas as pd

from src.eda.graph_topology import build_vote_graph, vote_edge_threshold


def _synthetic_panel() -> pd.DataFrame:
    rows: list[dict] = []
    codes = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    k = 0
    for i, a in enumerate(codes):
        for b in codes[i + 1 :]:
            k += 1
            rows.append(
                {
                    "year": 2020,
                    "iso3_a": a,
                    "iso3_b": b,
                    "vote_align": k / 10.0,
                }
            )
    return pd.DataFrame(rows)


def test_build_vote_graph_quantile_monotone_edges():
    df = _synthetic_panel()
    e_full = build_vote_graph(df, 2020, min_quantile=0.0).number_of_edges()
    e_med = build_vote_graph(df, 2020, min_quantile=0.5).number_of_edges()
    e_q90 = build_vote_graph(df, 2020, min_quantile=0.9).number_of_edges()
    assert e_full >= e_med >= e_q90
    assert e_q90 < e_full


def test_vote_edge_threshold_matches_quantile():
    df = _synthetic_panel()
    thr = vote_edge_threshold(df, 2020, 0.9)
    assert thr is not None
    assert thr == df["vote_align"].quantile(0.9)
