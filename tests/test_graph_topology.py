from __future__ import annotations

import networkx as nx
import pandas as pd

from src.eda.graph_topology import build_trade_digraph, symmetrized_trade_edges


def test_build_trade_digraph():
    df = pd.DataFrame(
        {
            "year": [2022, 2022],
            "iso3_exporter": ["A", "A"],
            "iso3_importer": ["B", "C"],
            "trade_weight": [0.6, 0.4],
        }
    )
    G = build_trade_digraph(df, 2022)
    assert G.number_of_nodes() == 3
    assert G.number_of_edges() == 2


def test_symmetrized_weights():
    df = pd.DataFrame(
        {
            "year": [2022, 2022],
            "iso3_exporter": ["A", "B"],
            "iso3_importer": ["B", "A"],
            "trade_weight": [0.8, 0.2],
        }
    )
    sym = symmetrized_trade_edges(df)
    row = sym[(sym["iso3_exporter"] == "A") & (sym["iso3_importer"] == "B")]
    assert abs(row["trade_weight"].iloc[0] - 0.5) < 1e-9
