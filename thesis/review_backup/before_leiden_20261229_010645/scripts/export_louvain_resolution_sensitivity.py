"""Louvain resolution sensitivity → reports/tables (primary panel, config graphs)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.data.io_utils import (
    filter_years,
    inference_year_bounds,
    load_config,
    political_column,
    setup_logging,
    timed_step,
    vote_edge_rule_label,
    vote_graph_weight_col,
    vote_min_quantile,
)
from src.eda.community_stability import louvain_resolution_sensitivity
from src.features.samples import get_sample
from src.features.weights import enrich_master_features

# Resolution grid: 0.5–3.0 inclusive, step 0.25 (default Louvain resolution = 1.0)
RESOLUTION_MIN = 0.5
RESOLUTION_MAX = 3.0
RESOLUTION_STEP = 0.25


def main() -> None:
    setup_logging()
    config = load_config("config/analysis.yaml")
    tab = Path("reports/tables")
    tab.mkdir(parents=True, exist_ok=True)

    y0, y1 = inference_year_bounds(config)
    gc = config.get("graphs", {})
    rs = int(gc.get("louvain_random_state", 42))
    cross_taus = list(gc.get("temporal_cross_nmi_tau", gc.get("temporal_nmi_tau", [1, 2, 3])))
    cross_bidir = bool(gc.get("cross_nmi_bidirectional", False))
    vote_q = vote_min_quantile(config)
    vote_wcol = vote_graph_weight_col(config)
    pol_col = political_column(config)
    sample_id = str(config.get("inference", {}).get("sample_id", "qap_ready"))

    resolutions = [
        round(float(x), 2)
        for x in np.arange(RESOLUTION_MIN, RESOLUTION_MAX + 1e-9, RESOLUTION_STEP)
    ]

    interim = Path("data/interim")
    master = enrich_master_features(pd.read_parquet(interim / "master_dyad_year.parquet"))
    unga = pd.read_parquet(interim / "unga_country_year.parquet")
    work = filter_years(master, y0, y1)
    work = get_sample(work, sample_id, unga_country_year=unga, political_col=pol_col)
    years = sorted(int(y) for y in work["year"].unique())

    with timed_step("louvain_resolution_sensitivity"):
        detail, summary = louvain_resolution_sensitivity(
            work,
            years,
            resolutions,
            cross_taus,
            random_state=rs,
            vote_min_quantile=vote_q,
            vote_weight_col=vote_wcol,
            political_col=pol_col,
            bidirectional=cross_bidir,
        )

    meta = {
        "panel": "primary",
        "year_start": y0,
        "year_end": y1,
        "sample_id": sample_id,
        "vote_edge_rule": vote_edge_rule_label(vote_q),
        "vote_weight_col": vote_wcol,
        "cross_taus": cross_taus,
        "resolution_min": RESOLUTION_MIN,
        "resolution_max": RESOLUTION_MAX,
        "resolution_step": RESOLUTION_STEP,
        "louvain_random_state": rs,
    }
    for col, val in meta.items():
        detail[col] = val if not isinstance(val, list) else str(val)
        summary[col] = val if not isinstance(val, list) else str(val)

    detail_path = tab / "louvain_resolution_cross_nmi_detail.csv"
    summary_path = tab / "louvain_resolution_sensitivity_summary.csv"
    detail.to_csv(detail_path, index=False)
    summary.sort_values("louvain_resolution").to_csv(summary_path, index=False)
    print(f"Wrote {summary_path} ({len(summary)} resolutions, years {y0}–{y1})")


if __name__ == "__main__":
    main()
