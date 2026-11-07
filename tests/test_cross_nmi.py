"""Tests for cross-network lead-lag NMI."""

from __future__ import annotations

from src.eda.community_stability import temporal_nmi_cross_network


def test_temporal_nmi_cross_network_trade_leads():
    wtn = {
        2020: {"A": 0, "B": 0, "C": 1},
        2021: {"A": 0, "B": 1, "C": 0},
    }
    vote = {
        2019: {"A": 0, "B": 0, "C": 1},
        2020: {"A": 0, "B": 0, "C": 1},
    }
    df = temporal_nmi_cross_network(wtn, vote, [2020, 2021], [1], bidirectional=False)
    assert len(df) == 2
    row_2020 = df[(df["year"] == 2020) & (df["tau"] == 1)].iloc[0]
    assert row_2020["lag_spec"] == "trade_t_vote_t_minus_tau"
    assert row_2020["nmi"] == 1.0
    row_2021 = df[(df["year"] == 2021) & (df["tau"] == 1)].iloc[0]
    assert row_2021["nmi"] < 1.0
    assert row_2021["n_nodes_matched"] == 3


def test_temporal_nmi_cross_network_bidirectional():
    wtn = {2020: {"A": 0, "B": 1}, 2021: {"A": 0, "B": 1}}
    vote = {2020: {"A": 0, "B": 1}, 2021: {"A": 1, "B": 0}}
    df = temporal_nmi_cross_network(wtn, vote, [2021], [1], bidirectional=True)
    assert len(df) == 2
    assert set(df["lag_spec"]) == {"trade_t_vote_t_minus_tau", "vote_t_trade_t_minus_tau"}


def test_temporal_nmi_cross_network_missing_year_skipped():
    wtn = {2022: {"A": 0}}
    vote = {2020: {"A": 0}}
    df = temporal_nmi_cross_network(wtn, vote, [2022], [1])
    assert df.empty
