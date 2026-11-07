"""Cross-network community congruence metrics."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.eda.community_stability import _labels_on_intersection


def cross_network_congruence(
    trade_part: dict[Any, int],
    vote_part: dict[Any, int],
    year: int,
) -> dict[str, float | int]:
    pair = _labels_on_intersection(trade_part, vote_part)
    if pair is None:
        return {
            "year": year,
            "nmi_trade_vote": float("nan"),
            "ari_trade_vote": float("nan"),
            "n_nodes_common": 0,
        }
    a, b = pair
    return {
        "year": year,
        "nmi_trade_vote": float(normalized_mutual_info_score(a, b)),
        "ari_trade_vote": float(adjusted_rand_score(a, b)),
        "n_nodes_common": len(a),
    }


def congruence_by_year(
    wtn_parts: dict[int, dict],
    vote_parts: dict[int, dict],
    years: list[int],
) -> pd.DataFrame:
    rows = [cross_network_congruence(wtn_parts[y], vote_parts[y], y) for y in years if y in wtn_parts and y in vote_parts]
    return pd.DataFrame(rows)
