"""Generate EDA tables and figures (same logic as notebooks/)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.io_utils import analysis_year_bounds, load_config, pick_baci_dyad_parquet, setup_logging
from src.visualization.plotly_eda import export_settings_from_config, save_figure

INTERIM = ROOT / "data" / "interim"
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"


def main() -> None:
    setup_logging()
    logging.getLogger("choreographer").setLevel(logging.WARNING)
    logging.getLogger("kaleido").setLevel(logging.WARNING)
    config = load_config(ROOT / "config" / "analysis.yaml")
    y0, y1 = analysis_year_bounds(config)
    export = export_settings_from_config(config)
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    dyad_path = pick_baci_dyad_parquet(INTERIM, config)
    trade = pd.read_parquet(dyad_path)
    summary = trade.groupby("year").agg(
        n_dyads=("exports_usd", "size"),
        total_exports_usd=("exports_usd", "sum"),
        n_exporters=("iso3_exporter", "nunique"),
    ).reset_index()
    summary.to_csv(TAB / "eda_trade_by_year.csv", index=False)

    fig = px.bar(
        summary,
        x="year",
        y="n_dyads",
        title="BACI directed dyads by year",
        labels={"n_dyads": "Directed dyads", "year": "Year"},
        color_discrete_sequence=["steelblue"],
    )
    save_figure(fig, FIG / "eda_trade_dyads_by_year", export=export)

    tot = trade.groupby(["year", "iso3_exporter"])["exports_usd"].transform("sum")
    trade = trade.assign(share=trade["exports_usd"] / tot)
    hhi = trade.groupby(["year", "iso3_exporter"])["share"].apply(lambda s: (s**2).sum())
    hhi = hhi.reset_index(name="export_hhi")
    fig = px.box(
        hhi,
        x="year",
        y="export_hhi",
        title="Export partner concentration (HHI)",
        labels={"export_hhi": "HHI", "year": "Year"},
        color_discrete_sequence=["coral"],
    )
    save_figure(fig, FIG / "eda_trade_export_hhi", export=export)
    trade.nlargest(15, "exports_usd").to_csv(TAB / "eda_trade_top_dyads.csv", index=False)

    country = pd.read_parquet(INTERIM / "unga_country_year.parquet")
    dyads = pd.read_parquet(INTERIM / "vote_dyad_year.parquet")
    focus = country[country["year"].between(y0, y1)]
    fig = px.histogram(
        focus,
        x="ideal_point_fp",
        color="year",
        nbins=30,
        barmode="overlay",
        opacity=0.55,
        histnorm="probability density",
        title=f"IdealPointFP distribution ({y0}–{y1})",
        labels={"ideal_point_fp": "IdealPointFP", "year": "Year"},
    )
    save_figure(fig, FIG / "eda_unga_idealpoint_by_year", export=export)
    dyads.groupby("year")["pol_dist"].describe().to_csv(TAB / "eda_unga_pol_dist_by_year.csv")
    pivot = country.pivot(index="iso3", columns="year", values="ideal_point_fp")
    if 2024 in pivot.columns and 2025 in pivot.columns:
        shift = (pivot[2025] - pivot[2024]).dropna()
        shift.iloc[shift.abs().argsort()[::-1][:20]].to_csv(
            TAB / "eda_unga_shift_2024_2025_top20.csv"
        )

    g = pd.read_parquet(INTERIM / "gravity_dyad_year.parquet")
    recent = g[g["year"] >= y0]
    recent[["distw_harmonic", "contig", "comlang_off"]].isna().mean().to_csv(
        TAB / "eda_gravity_missingness_recent.csv"
    )
    dist = recent["distw_harmonic"].dropna().to_numpy()
    counts, edges = np.histogram(dist, bins=50)
    hist_df = pd.DataFrame(
        {"distw_harmonic": edges[:-1], "count": counts, "bin_end": edges[1:]}
    )
    fig = px.bar(
        hist_df,
        x="distw_harmonic",
        y="count",
        title=f"Gravity: population-weighted distance ({y0}+)",
        labels={"distw_harmonic": "distw_harmonic (km)", "count": "Dyad-years"},
        color_discrete_sequence=["teal"],
    )
    save_figure(fig, FIG / "eda_gravity_distw_hist", export=export)

    trade_iso = set(trade["iso3_exporter"]) | set(trade["iso3_importer"])
    grav_iso = set(g["iso3_o"]) | set(g["iso3_d"])
    pd.DataFrame(
        {
            "n_trade_iso": [len(trade_iso)],
            "n_gravity_iso": [len(grav_iso)],
            "n_intersection": [len(trade_iso & grav_iso)],
        }
    ).to_csv(TAB / "eda_gravity_trade_iso_overlap.csv", index=False)

    master = pd.read_parquet(INTERIM / "master_dyad_year.parquet")
    by_year = master.groupby("year").agg(
        n=("exports_usd", "size"),
        share_pol=("pol_dist", lambda s: s.notna().mean()),
        share_grav=("distw_harmonic", lambda s: s.notna().mean()),
    ).reset_index()
    by_year.to_csv(TAB / "eda_master_completeness_by_year.csv", index=False)
    melt = by_year.melt(
        id_vars="year",
        value_vars=["share_pol", "share_grav"],
        var_name="field",
        value_name="share",
    )
    melt["field"] = melt["field"].map(
        {"share_pol": "pol_dist", "share_grav": "distw_harmonic"}
    )
    fig = px.bar(
        melt,
        x="year",
        y="share",
        color="field",
        barmode="group",
        title="Merge completeness on trade dyads",
        labels={"share": "Share non-missing", "year": "Year", "field": "Field"},
        range_y=[0, 1],
    )
    save_figure(fig, FIG / "eda_master_merge_completeness", export=export)
    master["gravity_join"].value_counts().to_csv(TAB / "eda_master_gravity_join_counts.csv")

    print("EDA artifacts written to", FIG, "and", TAB)
    print("Interactive: reports/figures/*.html")
    if export.png or export.pdf:
        print("Thesis static (if kaleido installed): reports/figures/*.png, *.pdf")
    print(json.loads((INTERIM / "data_quality_summary.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
