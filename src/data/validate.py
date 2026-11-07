from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data.io_utils import load_config, logger, pick_baci_dyad_parquet, resolve_path


def run(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config("config/analysis.yaml")
    interim = resolve_path(config, "interim")
    issues: list[str] = []

    try:
        trade = pd.read_parquet(pick_baci_dyad_parquet(interim, config))
    except FileNotFoundError:
        issues.append("Missing BACI dyad parquet")
        trade = None
    if trade is not None:
        if (trade["exports_usd"] < 0).any():
            issues.append("BACI: negative exports_usd")
        if (trade["iso3_exporter"] == trade["iso3_importer"]).any():
            issues.append("BACI: self-loops present")

    unga_path = interim / "unga_country_year.parquet"
    if unga_path.is_file():
        unga = pd.read_parquet(unga_path)
        dup = unga.duplicated(["iso3", "year"]).sum()
        if dup:
            issues.append(f"UNGA: {dup} duplicate iso3-year rows")
        z = unga["ideal_point_fp"]
        if z.min() < -4 or z.max() > 4:
            issues.append(f"UNGA: ideal points outside expected range [{z.min():.2f}, {z.max():.2f}]")

    grav_path = interim / "gravity_dyad_year.parquet"
    if grav_path.is_file():
        g = pd.read_parquet(grav_path, columns=["contig", "distw_harmonic"])
        bad_contig = ~g["contig"].dropna().isin([0, 1])
        if bad_contig.any():
            issues.append("Gravity: contig not in {0,1}")
        noncontig = g[g["contig"] == 0].dropna(subset=["distw_harmonic"])
        if (noncontig["distw_harmonic"] <= 0).any():
            issues.append(
                "Gravity: non-contiguous pairs with distw_harmonic <= 0 (CEPII edge cases; review in EDA)"
            )

    result = {"ok": len(issues) == 0, "issues": issues}
    if issues:
        logger.warning("Validation issues: %s", issues)
    else:
        logger.info("Validation passed")
    return result


if __name__ == "__main__":
    from src.data.io_utils import setup_logging

    setup_logging()
    run()
