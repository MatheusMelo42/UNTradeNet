"""Build processed dyad feature table from interim master."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.data.io_utils import ensure_dir, inference_year_bounds, load_config, logger, political_column, resolve_path
from src.features.samples import get_sample
from src.features.weights import add_political_lags, add_vote_align_lags, enrich_master_features


def build_feature_table(config: dict[str, Any] | None = None, *, write_full_panel: bool = True) -> pd.DataFrame:
    if config is None:
        config = load_config("config/analysis.yaml")
    interim = resolve_path(config, "interim")
    processed = ensure_dir(resolve_path(config, "processed"))
    inf = config.get("inference", {})
    sample_id = str(inf.get("sample_id", "qap_ready"))
    lags = list(inf.get("ppml", {}).get("lags", [1, 2, 3]))

    master = pd.read_parquet(interim / "master_dyad_year.parquet")
    unga = pd.read_parquet(interim / "unga_country_year.parquet")
    enriched = enrich_master_features(master)
    pol = political_column(config)
    enriched = add_vote_align_lags(enriched, lags)
    if pol != "vote_align":
        enriched = add_political_lags(enriched, pol, lags)

    if write_full_panel:
        full_path = processed / "dyad_features_full.parquet"
        enriched.to_parquet(full_path, index=False)
        logger.info("Wrote %s (%d rows)", full_path.name, len(enriched))

    y0, y1 = inference_year_bounds(config)
    sub = enriched[enriched["year"].between(y0, y1)]
    sub = get_sample(sub, sample_id, unga_country_year=unga, political_col=pol)
    out_path = processed / "dyad_features.parquet"
    sub.to_parquet(out_path, index=False)
    logger.info("Wrote %s (%d rows, sample=%s, years=%d-%d)", out_path.name, len(sub), sample_id, y0, y1)
    return sub


def main() -> None:
    from src.data.io_utils import setup_logging

    setup_logging()
    build_feature_table()


if __name__ == "__main__":
    main()
