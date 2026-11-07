"""Descriptive diagnostics for upcoming QAP and PPML."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _prep_regression_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_exports"] = np.log(out["exports_usd"].clip(lower=1.0))
    out["log_dist"] = np.log(out["distw_harmonic"].clip(lower=1.0))
    return out


def dyadic_spearman_table(df: pd.DataFrame, year: int | None = None) -> pd.DataFrame:
    cols = [
        "log_exports",
        "trade_weight",
        "vote_align",
        "log_dist",
        "contig",
        "comlang_off",
        "comlang_ethno",
    ]
    sub = _prep_regression_cols(df)
    if year is not None:
        sub = sub[sub["year"] == year]
    sub = sub.dropna(subset=[c for c in cols if c in sub.columns])
    use = [c for c in cols if c in sub.columns]
    return sub[use].corr(method="spearman")


def fig_spearman_heatmap(corr: pd.DataFrame, title: str = "Dyadic Spearman correlations") -> go.Figure:
    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=title,
    )
    return fig


def fig_log_exports_vs_distance(df: pd.DataFrame, year: int | None = None) -> go.Figure:
    sub = _prep_regression_cols(df)
    if year is not None:
        sub = sub[sub["year"] == year]
    sub = sub.dropna(subset=["log_exports", "log_dist", "contig"])
    sub["contig_label"] = sub["contig"].map({0.0: "Non-contiguous", 1.0: "Contiguous"})
    fig = px.scatter(
        sub.sample(min(8000, len(sub)), random_state=42) if len(sub) > 8000 else sub,
        x="log_dist",
        y="log_exports",
        color="contig_label",
        opacity=0.35,
        title="Log exports vs log distance (PPML gravity sanity)",
        labels={"log_dist": "log(distw_harmonic)", "log_exports": "log(exports_usd)"},
    )
    return fig


def fig_vote_align_vs_trade_weight(df: pd.DataFrame, year: int | None = None) -> go.Figure:
    sub = df.dropna(subset=["vote_align", "trade_weight"])
    if year is not None:
        sub = sub[sub["year"] == year]
    plot = sub.sample(min(8000, len(sub)), random_state=42) if len(sub) > 8000 else sub
    fig = px.density_heatmap(
        plot,
        x="vote_align",
        y="trade_weight",
        nbinsx=40,
        nbinsy=40,
        title="Vote alignment vs export reliance (MRQAP variables)",
        labels={"vote_align": "VoteAlign", "trade_weight": "Trade weight W_ij"},
    )
    return fig


def lagged_vote_align_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Share of dyads with vote_align at t-1 merged onto year t."""
    align = df[["year", "iso3_a", "iso3_b", "vote_align"]].drop_duplicates()
    align_lag = align.copy()
    align_lag["year"] = align_lag["year"] + 1
    align_lag = align_lag.rename(columns={"vote_align": "vote_align_lag1"})
    merged = df.merge(align_lag, on=["year", "iso3_a", "iso3_b"], how="left")
    rows = []
    for year, grp in merged.groupby("year", observed=True):
        rows.append(
            {
                "year": int(year),
                "n_dyads": len(grp),
                "share_lag1": float(grp["vote_align_lag1"].notna().mean()),
            }
        )
    return pd.DataFrame(rows)


def language_collinearity_summary(df: pd.DataFrame) -> pd.DataFrame:
    sub = df.dropna(subset=["comlang_off", "comlang_ethno"])
    rows = []
    for year, grp in sub.groupby("year", observed=True):
        both = ((grp["comlang_off"] == 1) & (grp["comlang_ethno"] == 1)).mean()
        off_only = ((grp["comlang_off"] == 1) & (grp["comlang_ethno"] == 0)).mean()
        rows.append(
            {
                "year": int(year),
                "share_both_lang_dummies": float(both),
                "share_off_only": float(off_only),
                "n_dyads": len(grp),
            }
        )
    return pd.DataFrame(rows)
