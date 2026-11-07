"""Tests for UN roll-call VoteSimilarity ingest."""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

from src.data.ingest_un_votes import (
    accumulate_rollcall_pairs,
    dyad_counts_to_frame,
    topic_l1_from_subjects,
)
from src.features.vote_similarity_sensitivity import filter_panel_vote_quantile


def test_topic_l1_from_subjects_pipe_and_dash():
    s = "RACIAL DISCRIMINATION|DISARMAMENT--UN. GENERAL ASSEMBLY"
    tags = topic_l1_from_subjects(s)
    assert tags == ["RACIAL DISCRIMINATION", "DISARMAMENT"]


def test_rollcall_agree_disagree_toy():
    agree: dict[tuple[str, str], int] = defaultdict(int)
    disagree: dict[tuple[str, str], int] = defaultdict(int)
    accumulate_rollcall_pairs(["USA", "CAN", "MEX"], [1, 1, -1], agree, disagree)
    assert agree[("CAN", "USA")] == 1
    assert disagree[("MEX", "USA")] == 1
    assert disagree[("CAN", "MEX")] == 1
    frame = dyad_counts_to_frame(agree, disagree, calendar_year=2012, topic_l1=None, min_mutual=1)
    assert len(frame) == 3
    usa_can = frame[(frame["iso3_a"] == "CAN") & (frame["iso3_b"] == "USA")].iloc[0]
    assert usa_can["vote_similarity"] == 1.0
    assert usa_can["vote_similarity_align"] == 1.0


def test_filter_panel_vote_quantile():
    df = pd.DataFrame(
        {
            "year": [2020, 2020, 2020, 2020],
            "iso3_a": ["A", "A", "B", "B"],
            "iso3_b": ["B", "B", "C", "C"],
            "iso3_exporter": ["A", "B", "B", "C"],
            "iso3_importer": ["B", "A", "C", "B"],
            "vote_align": [0.2, 0.2, 0.9, 0.9],
            "exports_usd": [1, 1, 1, 1],
        }
    )
    full = filter_panel_vote_quantile(df, "vote_align", 0.0)
    assert len(full) == 4
    top = filter_panel_vote_quantile(df, "vote_align", 0.75)
    assert len(top) == 2
    assert set(top["iso3_a"]) == {"B"}
