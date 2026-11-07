from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.io_utils import ensure_dir, load_config, logger, resolve_path, write_json


def _unga_year_filter(config: dict[str, Any]) -> tuple[int, int]:
    years = config["years"]
    y_end = years["analysis_end"]
    if config["unga"].get("include_2025", False):
        y_end = max(y_end, 2025)
    # Use bootstrap start when trade is bootstrap-only (harmonize uses trade years)
    y_start = min(years["analysis_start"], years["bootstrap_start"])
    return y_start, y_end


def _load_country_year(config: dict[str, Any]) -> pd.DataFrame:
    raw_dir = resolve_path(config, "raw_unga")
    fname = config["unga"]["source_file"]
    path = raw_dir / fname
    df = pd.read_csv(path)
    df = df.rename(
        columns={
            "iso3c": "iso3",
            "IdealPointFP": "ideal_point_fp",
            "NVotesFP": "n_votes_fp",
        }
    )
    y0, y1 = _unga_year_filter(config)
    df = df[(df["year"] >= y0) & (df["year"] <= y1)]
    df = df.dropna(subset=["iso3", "ideal_point_fp"])
    df["iso3"] = df["iso3"].astype(str).str.strip().str.upper()
    df["is_post_2024_break_period"] = df["year"] >= 2025
    keep = [
        "iso3",
        "year",
        "ideal_point_fp",
        "n_votes_fp",
        "Countryname",
        "ccode",
        "is_post_2024_break_period",
        "Q5%FP",
        "Q95%FP",
    ]
    keep = [c for c in keep if c in df.columns]
    out = df[keep].drop_duplicates(["iso3", "year"])
    return out


def _validate_dyads_sample(
    dyads: pd.DataFrame, country: pd.DataFrame, n_sample: int = 500
) -> dict[str, Any]:
    keys = _sorted_dyad_keys_for_validation(dyads["iso3_i"], dyads["iso3_j"])
    check = dyads[["year", "pol_dist"]].copy()
    check["iso3_a"] = keys["iso3_a"].values
    check["iso3_b"] = keys["iso3_b"].values
    sample = check.sample(min(n_sample, len(check)), random_state=42)
    merged = sample.merge(
        country.rename(columns={"iso3": "iso3_a", "ideal_point_fp": "z_a"}),
        on=["iso3_a", "year"],
        how="left",
    ).merge(
        country.rename(columns={"iso3": "iso3_b", "ideal_point_fp": "z_b"}),
        on=["iso3_b", "year"],
        how="left",
    )
    merged["recomputed"] = (merged["z_a"] - merged["z_b"]).abs()
    valid = merged.dropna(subset=["recomputed", "pol_dist"])
    if len(valid) == 0:
        return {"n_checked": 0, "max_abs_diff": None}
    diff = (valid["recomputed"] - valid["pol_dist"]).abs()
    return {
        "n_checked": int(len(valid)),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
    }


def _sorted_dyad_keys_for_validation(left: pd.Series, right: pd.Series) -> pd.DataFrame:
    iso3_a = np.where(left.values <= right.values, left.values, right.values)
    iso3_b = np.where(left.values <= right.values, right.values, left.values)
    return pd.DataFrame({"iso3_a": iso3_a, "iso3_b": iso3_b})


def _load_or_build_dyads(config: dict[str, Any], country: pd.DataFrame) -> pd.DataFrame:
    raw_dir = resolve_path(config, "raw_unga")
    dyad_path = raw_dir / config["unga"]["dyads_file"]
    y0, y1 = _unga_year_filter(config)

    if dyad_path.is_file():
        logger.info("Loading UNGA dyads from %s", dyad_path.name)
        dyads = pd.read_csv(
            dyad_path,
            usecols=["iso3c1", "iso3c2", "year", "AbsIdealDiff"],
        )
        dyads = dyads[(dyads["year"] >= y0) & (dyads["year"] <= y1)]
        dyads = dyads.rename(
            columns={
                "iso3c1": "iso3_i",
                "iso3c2": "iso3_j",
                "AbsIdealDiff": "pol_dist",
            }
        )
        dyads["iso3_i"] = dyads["iso3_i"].str.strip().str.upper()
        dyads["iso3_j"] = dyads["iso3_j"].str.strip().str.upper()
        dyads = dyads[dyads["iso3_i"] != dyads["iso3_j"]]
        dyads["is_post_2024_break_period"] = dyads["year"] >= 2025
        return dyads

    logger.info("Building UNGA dyads from country-year ideal points")
    frames: list[pd.DataFrame] = []
    for year, grp in country.groupby("year"):
        iso = grp["iso3"].values
        z = grp["ideal_point_fp"].values
        n = len(iso)
        ii, jj = np.triu_indices(n, k=1)
        pol = np.abs(z[ii] - z[jj])
        frames.append(
            pd.DataFrame(
                {
                    "iso3_i": iso[ii],
                    "iso3_j": iso[jj],
                    "year": year,
                    "pol_dist": pol,
                    "is_post_2024_break_period": year >= 2025,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def run(config: dict[str, Any]) -> dict[str, Any]:
    interim = ensure_dir(resolve_path(config, "interim"))
    country = _load_country_year(config)
    dyads = _load_or_build_dyads(config, country)
    validation = _validate_dyads_sample(dyads, country)

    country_path = interim / "unga_country_year.parquet"
    dyad_out = interim / "vote_dyad_year.parquet"
    country.to_parquet(country_path, index=False)
    dyads.to_parquet(dyad_out, index=False)

    meta = {
        "source_file": config["unga"]["source_file"],
        "years": sorted(country["year"].unique().tolist()),
        "n_country_years": int(len(country)),
        "n_dyads": int(len(dyads)),
        "include_2025": bool(config["unga"].get("include_2025", False)),
        "dyad_validation_sample": validation,
        "outputs": {
            "country_year": country_path.name,
            "vote_dyad_year": dyad_out.name,
        },
    }
    write_json(interim / "metadata_unga.json", meta)
    logger.info("Wrote UNGA interim (%d country-years, %d dyads)", len(country), len(dyads))
    return meta


if __name__ == "__main__":
    from src.data.io_utils import setup_logging

    setup_logging()
    run(load_config("config/analysis.yaml"))
