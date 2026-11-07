from __future__ import annotations

from sklearn.metrics import normalized_mutual_info_score

from src.eda.community_stability import temporal_nmi_same_network


def test_temporal_nmi_identical_partitions():
    parts = {
        2022: {"A": 0, "B": 0, "C": 1},
        2023: {"A": 0, "B": 0, "C": 1},
    }
    df = temporal_nmi_same_network(parts, [2022, 2023], [1], "wtn")
    row = df[(df["year"] == 2023) & (df["tau"] == 1)].iloc[0]
    assert row["nmi"] == 1.0
