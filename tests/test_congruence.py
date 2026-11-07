from __future__ import annotations

import pandas as pd

from src.models.congruence import cross_network_congruence


def test_cross_network_congruence_perfect_match():
    part = {"A": 0, "B": 0, "C": 1, "D": 1}
    out = cross_network_congruence(part, part, 2020)
    assert out["n_nodes_common"] == 4
    assert out["nmi_trade_vote"] == 1.0
    assert out["ari_trade_vote"] == 1.0


def test_cross_network_congruence_disjoint_labels():
    t = {"A": 0, "B": 0, "C": 1, "D": 1}
    v = {"A": 1, "B": 1, "C": 0, "D": 0}
    out = cross_network_congruence(t, v, 2020)
    assert out["nmi_trade_vote"] == 1.0
