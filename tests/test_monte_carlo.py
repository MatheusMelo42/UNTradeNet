from __future__ import annotations

import pandas as pd

from src.models.monte_carlo_congruence import _shuffle_partition_labels
import numpy as np


def test_shuffle_preserves_label_multiset():
    part = {"A": 0, "B": 0, "C": 1, "D": 2}
    rng = np.random.default_rng(0)
    sh = _shuffle_partition_labels(part, rng)
    assert sorted(part.values()) == sorted(sh.values())
    assert set(part.keys()) == set(sh.keys())
