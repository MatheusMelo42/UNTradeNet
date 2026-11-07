"""Country name labeling for Gephi tables."""

from __future__ import annotations

import pandas as pd

from src.visualization.gephi_country_names import (
    apply_country_names_to_edges,
    apply_country_names_to_nodes,
)
from src.visualization.gephi_export import _finalize_gephi_nodes


def test_apply_country_names_nodes_and_edges():
    name_map = {"USA": "United States", "BRA": "Brazil"}
    nodes = pd.DataFrame(
        {
            "iso3": ["USA", "BRA"],
            "year": [2024, 2024],
            "ModularityClass": [1, 2],
        }
    )
    edges = pd.DataFrame(
        {
            "Source": ["USA"],
            "Target": ["BRA"],
            "Weight": [0.5],
            "year": [2024],
        }
    )
    out_n = _finalize_gephi_nodes(nodes, name_map)
    assert list(out_n["Id"]) == ["United States", "Brazil"]
    assert list(out_n["Label"]) == ["United States", "Brazil"]
    assert list(out_n["iso3"]) == ["USA", "BRA"]

    out_e = apply_country_names_to_edges(edges, name_map)
    assert out_e.iloc[0]["Source"] == "United States"
    assert out_e.iloc[0]["Target"] == "Brazil"
