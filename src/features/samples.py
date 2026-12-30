"""Analytical sample definitions for QAP, PPML, and network inference."""

from __future__ import annotations

import pandas as pd

SAMPLE_IDS = ("full_trade", "qap_ready", "ppml_ready", "core_unga")

# Left out of the primary samples (qap_ready, ppml_ready). None = every year.
# SCG is the code of Serbia and Montenegro until 2005. core_unga keeps both countries.
PRIMARY_EXCLUSIONS: dict[str, tuple[int, ...] | None] = {"SRB": None, "SCG": None, "CIV": (2024,)}


def drop_primary_exclusions(df: pd.DataFrame) -> pd.DataFrame:
    drop = pd.Series(False, index=df.index)
    for iso3, years in PRIMARY_EXCLUSIONS.items():
        hit = (df["iso3_exporter"] == iso3) | (df["iso3_importer"] == iso3)
        drop |= hit if years is None else hit & df["year"].isin(years)
    return df[~drop]


def filter_full_trade(df: pd.DataFrame) -> pd.DataFrame:
    return df.copy()


def filter_qap_ready(df: pd.DataFrame, *, political_col: str = "vote_align") -> pd.DataFrame:
    required = [
        "trade_weight",
        political_col,
        "distw_harmonic",
        "contig",
        "comlang_off",
        "iso3_exporter",
        "iso3_importer",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"qap_ready missing columns: {missing}")
    out = df.dropna(
        subset=["trade_weight", political_col, "distw_harmonic", "contig", "comlang_off"]
    )
    out = drop_primary_exclusions(out)
    return out[out["iso3_exporter"] != out["iso3_importer"]].copy()


def filter_ppml_ready(df: pd.DataFrame, *, political_col: str = "vote_align") -> pd.DataFrame:
    out = filter_qap_ready(df, political_col=political_col)
    return out[out["exports_usd"] > 0].copy()


def filter_core_unga(df: pd.DataFrame, unga_country_year: pd.DataFrame) -> pd.DataFrame:
    keys = unga_country_year[["iso3", "year"]].drop_duplicates()
    exp = df.merge(keys, left_on=["iso3_exporter", "year"], right_on=["iso3", "year"], how="inner")
    exp = exp.drop(columns=["iso3"])
    imp = exp.merge(
        keys,
        left_on=["iso3_importer", "year"],
        right_on=["iso3", "year"],
        how="inner",
        suffixes=("", "_imp"),
    )
    return imp.drop(columns=["iso3"], errors="ignore")


def get_sample(
    df: pd.DataFrame,
    sample_id: str,
    *,
    unga_country_year: pd.DataFrame | None = None,
    political_col: str = "vote_align",
) -> pd.DataFrame:
    if sample_id == "full_trade":
        return filter_full_trade(df)
    if sample_id == "qap_ready":
        return filter_qap_ready(df, political_col=political_col)
    if sample_id == "ppml_ready":
        return filter_ppml_ready(df, political_col=political_col)
    if sample_id == "core_unga":
        if unga_country_year is None:
            raise ValueError("core_unga requires unga_country_year")
        return filter_core_unga(df, unga_country_year)
    raise ValueError(f"Unknown sample_id: {sample_id}")


def summarize_samples(
    df: pd.DataFrame,
    *,
    unga_country_year: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows: list[dict] = []
    for sid in SAMPLE_IDS:
        try:
            sub = get_sample(df, sid, unga_country_year=unga_country_year)
        except (KeyError, ValueError):
            continue
        countries = set(sub["iso3_exporter"]) | set(sub["iso3_importer"])
        rows.append(
            {
                "sample_id": sid,
                "n_dyads": len(sub),
                "n_countries": len(countries),
                "years": ",".join(str(y) for y in sorted(sub["year"].unique())),
                "n_years": sub["year"].nunique(),
            }
        )
    return pd.DataFrame(rows)
