from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.io_utils import ensure_dir, load_config, logger, pick_baci_dyad_parquet, resolve_path, write_json


def _sorted_dyad_keys(left: pd.Series, right: pd.Series) -> pd.DataFrame:
    iso3_a = np.where(left.values <= right.values, left.values, right.values)
    iso3_b = np.where(left.values <= right.values, right.values, left.values)
    return pd.DataFrame({"iso3_a": iso3_a, "iso3_b": iso3_b})


def _normalize_vote_dyads(vote_dyad: pd.DataFrame) -> pd.DataFrame:
    keys = _sorted_dyad_keys(vote_dyad["iso3_i"], vote_dyad["iso3_j"])
    out = keys.copy()
    out["year"] = vote_dyad["year"].values
    out["pol_dist"] = vote_dyad["pol_dist"].values
    if "is_post_2024_break_period" in vote_dyad.columns:
        out["is_post_2024_break_period"] = vote_dyad["is_post_2024_break_period"].values
        return out.groupby(["iso3_a", "iso3_b", "year"], as_index=False).agg(
            pol_dist=("pol_dist", "first"),
            is_post_2024_break_period=("is_post_2024_break_period", "max"),
        )
    return out.groupby(["iso3_a", "iso3_b", "year"], as_index=False)["pol_dist"].first()


def run(config: dict[str, Any]) -> dict[str, Any]:
    interim = ensure_dir(resolve_path(config, "interim"))
    reports = ensure_dir(resolve_path(config, "reports_tables"))

    trade_path = pick_baci_dyad_parquet(interim, config)
    trade = pd.read_parquet(trade_path)
    vote_dyad = pd.read_parquet(interim / "vote_dyad_year.parquet")
    grav_year = pd.read_parquet(interim / "gravity_dyad_year.parquet")
    grav_static = pd.read_parquet(interim / "gravity_dyad_static.parquet")
    country_gdp_path = interim / "gravity_country_year.parquet"
    country_gdp = pd.read_parquet(country_gdp_path) if country_gdp_path.is_file() else pd.DataFrame()
    unga_country = pd.read_parquet(interim / "unga_country_year.parquet")

    sym = _sorted_dyad_keys(trade["iso3_exporter"], trade["iso3_importer"])
    trade = pd.concat([trade.reset_index(drop=True), sym.reset_index(drop=True)], axis=1)

    vote_key = _normalize_vote_dyads(vote_dyad)
    master = trade.merge(vote_key, on=["iso3_a", "iso3_b", "year"], how="left")

    control_cols = [
        "dist",
        "distw_harmonic",
        "contig",
        "comlang_off",
        "comlang_ethno",
        "fta_wto",
        "rta_coverage",
    ]
    control_cols = [c for c in control_cols if c in grav_year.columns]
    gdp_dyad_cols = [c for c in ("gdp_o", "gdp_d") if c in grav_year.columns]

    grav_y = grav_year.rename(
        columns={"iso3_o": "iso3_exporter", "iso3_d": "iso3_importer"}
    )
    merge_cols = ["iso3_exporter", "iso3_importer", "year"] + control_cols + gdp_dyad_cols
    master = master.merge(
        grav_y[merge_cols],
        on=["iso3_exporter", "iso3_importer", "year"],
        how="left",
    )
    if gdp_dyad_cols:
        if "gdp_o" in master.columns:
            master["gdp_usd_exporter"] = master["gdp_o"]
        if "gdp_d" in master.columns:
            master["gdp_usd_importer"] = master["gdp_d"]
        master = master.drop(columns=[c for c in gdp_dyad_cols if c in master.columns])

    if not country_gdp.empty:
        gdp_exp = country_gdp.rename(
            columns={"iso3": "iso3_exporter", "gdp": "gdp_usd_exporter_cy"}
        )
        master = master.merge(gdp_exp, on=["iso3_exporter", "year"], how="left")
        gdp_imp = country_gdp.rename(
            columns={"iso3": "iso3_importer", "gdp": "gdp_usd_importer_cy"}
        )
        master = master.merge(gdp_imp, on=["iso3_importer", "year"], how="left")
        if "gdp_usd_exporter" not in master.columns:
            master["gdp_usd_exporter"] = np.nan
        if "gdp_usd_importer" not in master.columns:
            master["gdp_usd_importer"] = np.nan
        master["gdp_usd_exporter"] = master["gdp_usd_exporter"].fillna(master["gdp_usd_exporter_cy"])
        master["gdp_usd_importer"] = master["gdp_usd_importer"].fillna(master["gdp_usd_importer_cy"])
        master = master.drop(columns=["gdp_usd_exporter_cy", "gdp_usd_importer_cy"], errors="ignore")

    static = grav_static.rename(
        columns={"iso3_o": "iso3_exporter", "iso3_d": "iso3_importer"}
    )
    static_controls = [c for c in control_cols if c in static.columns]
    master = master.merge(
        static[["iso3_exporter", "iso3_importer"] + static_controls],
        on=["iso3_exporter", "iso3_importer"],
        how="left",
        suffixes=("", "_static"),
    )
    for col in static_controls:
        static_col = f"{col}_static"
        if static_col in master.columns:
            master[col] = master[col].fillna(master[static_col])
            master = master.drop(columns=[static_col])

    master["gravity_join"] = np.where(
        master["distw_harmonic"].notna(),
        "dyad_year",
        "static_or_missing",
    )

    from src.features.weights import attach_agreement_fp

    master = attach_agreement_fp(master, unga_country, config)

    out_path = interim / "master_dyad_year.parquet"
    master.to_parquet(out_path, index=False)

    trade_countries = set(trade["iso3_exporter"]) | set(trade["iso3_importer"])
    unga_countries = set(unga_country["iso3"])
    crosswalk = pd.DataFrame(
        [
            {"category": "in_trade_not_unga", "iso3": iso}
            for iso in sorted(trade_countries - unga_countries)
        ]
        + [
            {"category": "in_unga_not_trade", "iso3": iso}
            for iso in sorted(unga_countries - trade_countries)
        ]
    )
    crosswalk_path = reports / "iso3_crosswalk_report.csv"
    crosswalk.to_csv(crosswalk_path, index=False)

    n = len(master)
    quality = {
        "n_trade_dyads": n,
        "baci_source": trade_path.name,
        "years": sorted(trade["year"].unique().tolist()),
        "share_with_pol_dist": float(master["pol_dist"].notna().mean()) if n else 0.0,
        "share_with_agree_fp": float(master["agree_fp"].notna().mean())
        if n and "agree_fp" in master.columns
        else 0.0,
        "share_with_distw_harmonic": float(master["distw_harmonic"].notna().mean())
        if n
        else 0.0,
        "share_with_gdp_exporter": float(master.get("gdp_usd_exporter", pd.Series(dtype=float)).notna().mean())
        if n and "gdp_usd_exporter" in master.columns
        else 0.0,
        "gravity_join_counts": master["gravity_join"].value_counts().to_dict(),
        "n_in_trade_not_unga": int(len(trade_countries - unga_countries)),
        "n_in_unga_not_trade": int(len(unga_countries - trade_countries)),
        "outputs": {
            "master_dyad_year": out_path.name,
            "iso3_crosswalk_report": "reports/tables/iso3_crosswalk_report.csv",
        },
    }
    write_json(interim / "data_quality_summary.json", quality)
    logger.info("Wrote master_dyad_year (%d rows)", n)
    return quality


if __name__ == "__main__":
    from src.data.io_utils import setup_logging

    setup_logging()
    run(load_config("config/analysis.yaml"))
