from __future__ import annotations

import pandas as pd

from src.eda.weights import add_export_reliance, add_vote_align


def test_trade_weight_sums_to_one():
    df = pd.DataFrame(
        {
            "year": [2022, 2022, 2022],
            "iso3_exporter": ["A", "A", "A"],
            "iso3_importer": ["B", "C", "D"],
            "exports_usd": [100.0, 200.0, 700.0],
        }
    )
    out = add_export_reliance(df)
    assert abs(out["trade_weight"].sum() - 1.0) < 1e-9
    assert out["trade_weight"].iloc[2] == 0.7


def test_vote_align_bounded():
    df = pd.DataFrame(
        {
            "year": [2022, 2022, 2022],
            "pol_dist": [0.0, 1.0, 2.0],
        }
    )
    out = add_vote_align(df)
    assert out["vote_align"].min() >= 0.0
    assert out["vote_align"].max() <= 1.0
    assert out.loc[0, "vote_align"] == 1.0
