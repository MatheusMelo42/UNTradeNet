from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data.io_utils import ensure_dir, load_config, logger, resolve_path, write_json

GRAVITY_COLS = [
    "year",
    "iso3_o",
    "iso3_d",
    "country_exists_o",
    "country_exists_d",
    "dist",
    "distw_harmonic",
    "contig",
    "comlang_off",
    "comlang_ethno",
    "fta_wto",
    "rta_coverage",
    "gdp_o",
    "gdp_d",
]


def _read_gravity_chunks(path: Path, chunk_size: int) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        cols = [c for c in GRAVITY_COLS if c in chunk.columns]
        chunk = chunk[cols].copy()
        chunk["iso3_o"] = chunk["iso3_o"].astype(str).str.strip().str.upper()
        chunk["iso3_d"] = chunk["iso3_d"].astype(str).str.strip().str.upper()
        chunk = chunk[chunk["iso3_o"] != chunk["iso3_d"]]
        if "country_exists_o" in chunk.columns and "country_exists_d" in chunk.columns:
            chunk = chunk[(chunk["country_exists_o"] == 1) & (chunk["country_exists_d"] == 1)]
        dist_cols = [c for c in ("dist", "distw_harmonic") if c in chunk.columns]
        if dist_cols:
            chunk = chunk.dropna(subset=dist_cols, how="all")
        parts.append(chunk)
    return pd.concat(parts, ignore_index=True)


def _build_country_year_gdp(dyad_year: pd.DataFrame) -> pd.DataFrame:
    """Country-year GDP from CEPII dyad file (gdp_o / gdp_d are country-level)."""
    if "gdp_o" not in dyad_year.columns or "gdp_d" not in dyad_year.columns:
        return pd.DataFrame(columns=["iso3", "year", "gdp"])
    exp = dyad_year[["year", "iso3_o", "gdp_o"]].rename(columns={"iso3_o": "iso3", "gdp_o": "gdp"})
    imp = dyad_year[["year", "iso3_d", "gdp_d"]].rename(columns={"iso3_d": "iso3", "gdp_d": "gdp"})
    stacked = pd.concat([exp, imp], ignore_index=True)
    stacked = stacked.dropna(subset=["gdp"])
    stacked["iso3"] = stacked["iso3"].astype(str).str.strip().str.upper()
    return stacked.groupby(["iso3", "year"], as_index=False)["gdp"].first()


def _build_static(dyad_year: pd.DataFrame) -> pd.DataFrame:
    """Latest year row per directed pair for time-invariant controls."""
    static_cols = [
        "iso3_o",
        "iso3_d",
        "dist",
        "distw_harmonic",
        "contig",
        "comlang_off",
        "comlang_ethno",
    ]
    static_cols = [c for c in static_cols if c in dyad_year.columns]
    idx = dyad_year.groupby(["iso3_o", "iso3_d"])["year"].idxmax()
    latest = dyad_year.loc[idx, ["year"] + static_cols].rename(columns={"year": "gravity_year_source"})
    return latest.reset_index(drop=True)


def run(config: dict[str, Any]) -> dict[str, Any]:
    grav_dir = resolve_path(config, "raw_gravity")
    main_file = config["gravity"]["main_file"]
    path = grav_dir / main_file
    if not path.is_file():
        raise FileNotFoundError(path)

    chunk_size = int(config["ingestion"]["gravity_chunk_size"])
    interim = ensure_dir(resolve_path(config, "interim"))

    logger.info("Reading Gravity (chunked) from %s", path.name)
    dyad_year = _read_gravity_chunks(path, chunk_size)
    static = _build_static(dyad_year)
    country_gdp = _build_country_year_gdp(dyad_year)

    dy_path = interim / "gravity_dyad_year.parquet"
    st_path = interim / "gravity_dyad_static.parquet"
    cy_path = interim / "gravity_country_year.parquet"
    dyad_year.to_parquet(dy_path, index=False)
    static.to_parquet(st_path, index=False)
    country_gdp.to_parquet(cy_path, index=False)

    meta = {
        "source_file": main_file,
        "years": sorted(dyad_year["year"].unique().tolist()),
        "year_min": int(dyad_year["year"].min()),
        "year_max": int(dyad_year["year"].max()),
        "n_dyad_years": int(len(dyad_year)),
        "n_static_pairs": int(len(static)),
        "outputs": {
            "gravity_dyad_year": dy_path.name,
            "gravity_dyad_static": st_path.name,
            "gravity_country_year": cy_path.name,
        },
    }
    write_json(interim / "metadata_gravity.json", meta)
    logger.info("Wrote Gravity interim (%d dyad-years)", len(dyad_year))
    return meta


if __name__ == "__main__":
    from src.data.io_utils import setup_logging

    setup_logging()
    run(load_config("config/analysis.yaml"))
