from __future__ import annotations

import pandas as pd

from src.features.weights import add_export_reliance, add_vote_align, add_vote_align_lags


def test_lags_by_dyad():
    df = pd.DataFrame(
        {
            "year": [2020, 2021, 2022, 2020, 2021, 2022],
            "iso3_exporter": ["A"] * 3 + ["B"] * 3,
            "iso3_importer": ["C"] * 3 + ["D"] * 3,
            "exports_usd": [1.0] * 6,
            "pol_dist": [1.0] * 6,
        }
    )
    df = add_vote_align(add_export_reliance(df))
    out = add_vote_align_lags(df, [1])
    row = out[(out["iso3_exporter"] == "A") & (out["iso3_importer"] == "C") & (out["year"] == 2021)]
    assert row["vote_align_lag1"].iloc[0] == out[
        (out["iso3_exporter"] == "A") & (out["iso3_importer"] == "C") & (out["year"] == 2020)
    ]["vote_align"].iloc[0]


def test_lags_respect_gap_years():
    df = pd.DataFrame(
        {
            "year": [2019, 2021],
            "iso3_exporter": ["A", "A"],
            "iso3_importer": ["C", "C"],
            "exports_usd": [1.0, 1.0],
            "pol_dist": [0.5, 1.0],
        }
    )
    out = add_vote_align_lags(add_vote_align(add_export_reliance(df)), [1, 2])
    row = out[out["year"] == 2021].iloc[0]
    assert pd.isna(row["vote_align_lag1"])
    assert row["vote_align_lag2"] == out[out["year"] == 2019]["vote_align"].iloc[0]
