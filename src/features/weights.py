"""Phase 2 dyadic weights."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.io_utils import resolve_path


def add_export_reliance(df: pd.DataFrame) -> pd.DataFrame:
    """W_ij,t = Exports_ij,t / sum_k Exports_ik,t per exporter-year."""
    out = df.copy()
    if "exports_usd" not in out.columns:
        raise KeyError("exports_usd required for export reliance")
    totals = out.groupby(["year", "iso3_exporter"], observed=True)["exports_usd"].transform("sum")
    out["trade_weight"] = out["exports_usd"] / totals
    return out


def add_vote_align(df: pd.DataFrame) -> pd.DataFrame:
    """
    VoteAlign_ij,t = 1 - PolDist_ij,t / max(PolDist_t) with max per calendar year.
    """
    out = df.copy()
    if "pol_dist" not in out.columns:
        raise KeyError("pol_dist required for vote alignment")
    max_by_year = out.groupby("year", observed=True)["pol_dist"].transform("max")
    out["pol_dist_max"] = max_by_year
    out["vote_align"] = 1.0 - (out["pol_dist"] / max_by_year)
    return out


def add_vote_align_lags(df: pd.DataFrame, lags: list[int] | None = None) -> pd.DataFrame:
    """Add vote_align_lag{L} by exporter-importer dyad."""
    return add_political_lags(df, "vote_align", lags)


def add_political_lags(
    df: pd.DataFrame,
    col: str,
    lags: list[int] | None = None,
) -> pd.DataFrame:
    """Lag dyadic political column by directed exporter-importer pair."""
    lags = lags or [1]
    if col not in df.columns:
        raise KeyError(col)
    out = df.sort_values(["iso3_exporter", "iso3_importer", "year"]).copy()
    for lag in lags:
        lag_col = f"{col}_lag{lag}"
        # Match on calendar year. A positional shift() would pull an older value
        # whenever a dyad has a gap year (no recorded trade).
        keys = ["iso3_exporter", "iso3_importer", "year"]
        past = out[keys + [col]].assign(year=out["year"] + lag).rename(columns={col: lag_col})
        matched = out[keys].merge(past, on=keys, how="left", validate="one_to_one")
        out[lag_col] = matched[lag_col].to_numpy()
    return out


def attach_agreement_fp(
    df: pd.DataFrame,
    unga_country_year: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Merge Voeten FP dyadic ``agree`` as ``agree_fp`` on iso3_a, iso3_b, year."""
    raw_dir = resolve_path(config, "raw_unga")
    path = raw_dir / "AgreementScores.csv"
    if not path.is_file():
        return df
    agree = pd.read_csv(path, usecols=["ccode1", "ccode2", "year", "agree"])
    cc_map = unga_country_year.drop_duplicates(subset=["year", "ccode"])[["year", "ccode", "iso3"]]
    m = agree.merge(cc_map, left_on=["year", "ccode1"], right_on=["year", "ccode"], how="inner")
    m = m.merge(
        cc_map.rename(columns={"iso3": "iso3_b", "ccode": "ccode_b"}),
        left_on=["year", "ccode2"],
        right_on=["year", "ccode_b"],
        how="inner",
    )
    iso_a = np.minimum(m["iso3"].values, m["iso3_b"].values)
    iso_b = np.maximum(m["iso3"].values, m["iso3_b"].values)
    keys = m.assign(iso3_a=iso_a, iso3_b=iso_b, agree_fp=m["agree"].values)[
        ["iso3_a", "iso3_b", "year", "agree_fp"]
    ].drop_duplicates(subset=["iso3_a", "iso3_b", "year"], keep="first")
    return df.merge(keys, on=["iso3_a", "iso3_b", "year"], how="left")


def enrich_master_features(df: pd.DataFrame) -> pd.DataFrame:
    return add_vote_align(add_export_reliance(df))
