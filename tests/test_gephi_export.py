"""Tests for Gephi edge export."""

from __future__ import annotations

import pandas as pd
import pytest

from src.visualization.gephi_export import build_gephi_edge_tables, format_time_interval, validate_time_interval


def test_iso_year_format():
    assert format_time_interval(2024) == "2024"


def test_validate_time_interval():
    s = pd.Series(["2022", "2023", "2024"])
    validate_time_interval(s)
    with pytest.raises(ValueError):
        validate_time_interval(pd.Series(["22/01/2024"]))


def test_build_gephi_vote_edges_respect_quantile_threshold():
    """Stricter VoteAlign quantile should yield fewer vote edges than the full dyad panel."""
    rows: list[dict] = []
    for i, a in enumerate(["USA", "BRA", "DEU", "JPN"]):
        for j, b in enumerate(["USA", "BRA", "DEU", "JPN"][i + 1 :]):
            rows.append(
                {
                    "year": 2012,
                    "iso3_a": a,
                    "iso3_b": b,
                    "vote_align": 0.2 + 0.1 * (i + j),
                    "iso3_exporter": a,
                    "iso3_importer": b,
                    "trade_weight": 0.01,
                }
            )
    master = pd.DataFrame(rows)
    years = [2012]
    _, full = build_gephi_edge_tables(master, years, vote_min_quantile=0.0)
    _, sparse = build_gephi_edge_tables(master, years, vote_min_quantile=0.9)
    assert len(sparse) < len(full)

