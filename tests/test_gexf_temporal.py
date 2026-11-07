"""Dynamic GEXF temporal export."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from src.visualization.gexf_temporal import write_gexf_temporal

GEXF_NS = "http://www.gexf.net/1.2draft"


def test_write_gexf_temporal_dynamic_spells(tmp_path: Path):
    name_map = {"USA": "United States", "BRA": "Brazil"}
    nodes = pd.DataFrame(
        {
            "iso3": ["USA", "BRA", "USA", "BRA"],
            "year": [2012, 2012, 2013, 2013],
            "ModularityClass": [0, 1, 0, 1],
        }
    )
    edges = pd.DataFrame(
        {
            "Source": ["USA", "USA"],
            "Target": ["BRA", "BRA"],
            "Weight": [0.4, 0.6],
            "year": [2012, 2013],
        }
    )
    out = tmp_path / "test_temporal.gexf"
    write_gexf_temporal(
        out,
        nodes,
        edges,
        directed=True,
        graph_label="test",
        year_start=2012,
        year_end=2013,
        name_map=name_map,
    )
    root = ET.parse(out).getroot()
    graph = root.find(f"{{{GEXF_NS}}}graph")
    assert graph is not None
    assert graph.get("mode") == "dynamic"
    assert graph.get("timeformat") == "integer"
    spells = graph.findall(f".//{{{GEXF_NS}}}spell")
    assert len(spells) >= 2
    edge = graph.find(f".//{{{GEXF_NS}}}edge")
    assert edge is not None
    assert edge.get("source") == "United States"
    assert edge.get("target") == "Brazil"
