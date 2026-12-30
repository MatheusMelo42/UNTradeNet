"""Generate extended EDA tables and Plotly/Kaleido figures for networks and regressions."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.io_utils import analysis_year_bounds, load_config, setup_logging  # noqa: E402
from src.eda.network_preview import network_summary_by_year, top_trade_edges_for_plot  # noqa: E402
from src.eda.regression_diagnostics import (  # noqa: E402
    dyadic_spearman_table,
    fig_log_exports_vs_distance,
    fig_spearman_heatmap,
    fig_vote_align_vs_trade_weight,
    lagged_vote_align_coverage,
    language_collinearity_summary,
)
from src.eda.samples import summarize_samples  # noqa: E402
from src.eda.weights import enrich_master_features  # noqa: E402
from src.visualization.plotly_eda import export_settings_from_config, save_figure  # noqa: E402

INTERIM = ROOT / "data" / "interim"
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"


def _load_master() -> tuple[pd.DataFrame, pd.DataFrame]:
    master = pd.read_parquet(INTERIM / "master_dyad_year.parquet")
    unga = pd.read_parquet(INTERIM / "unga_country_year.parquet")
    return enrich_master_features(master), unga


def main() -> None:
    setup_logging()
    logging.getLogger("choreographer").setLevel(logging.WARNING)
    logging.getLogger("kaleido").setLevel(logging.WARNING)
    config = load_config(ROOT / "config" / "analysis.yaml")
    y0, y1 = analysis_year_bounds(config)
    export = export_settings_from_config(config)
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    master, unga = _load_master()
    qap = master.dropna(
        subset=["trade_weight", "vote_align", "distw_harmonic", "contig", "comlang_off"]
    )

    summarize_samples(master, unga_country_year=unga).to_csv(TAB / "eda_sample_summary.csv", index=False)

    weight_stats = qap.groupby("year").agg(
        trade_weight_mean=("trade_weight", "mean"),
        trade_weight_median=("trade_weight", "median"),
        vote_align_mean=("vote_align", "mean"),
        vote_align_median=("vote_align", "median"),
        n_dyads=("trade_weight", "size"),
    ).reset_index()
    weight_stats.to_csv(TAB / "eda_trade_weight_by_year.csv", index=False)
    weight_stats.to_csv(TAB / "eda_vote_align_by_year.csv", index=False)

    net = network_summary_by_year(master)
    net.to_csv(TAB / "eda_network_summary_by_year.csv", index=False)

    for year in sorted(master["year"].unique()):
        corr = dyadic_spearman_table(qap, year=int(year))
        corr.to_csv(TAB / f"eda_dyadic_spearman_{year}.csv")
    dyadic_spearman_table(qap).to_csv(TAB / "eda_dyadic_spearman_pooled.csv")

    lagged_vote_align_coverage(master).to_csv(TAB / "eda_lagged_vote_align_coverage.csv", index=False)
    language_collinearity_summary(master).to_csv(TAB / "eda_language_collinearity.csv", index=False)

    save_figure(fig_vote_align_vs_trade_weight(qap), FIG / "eda_vote_align_vs_trade_weight", export=export)
    save_figure(fig_log_exports_vs_distance(qap), FIG / "eda_log_exports_vs_distance", export=export)
    save_figure(
        fig_spearman_heatmap(dyadic_spearman_table(qap), title="Pooled dyadic Spearman (QAP/PPML preview)"),
        FIG / "eda_dyadic_spearman_heatmap",
        export=export,
    )

    fig = px.bar(
        net,
        x="year",
        y="trade_n_communities",
        title="Louvain preview: trade communities (symmetrized W)",
        labels={"trade_n_communities": "# communities"},
    )
    save_figure(fig, FIG / "eda_trade_communities_by_year", export=export)

    fig = px.line(
        net,
        x="year",
        y=["vote_louvain_modularity_med", "vote_louvain_modularity_full"],
        title="Louvain preview: vote modularity (median vs full graph)",
        labels={"value": "Modularity", "variable": "Graph rule"},
    )
    save_figure(fig, FIG / "eda_vote_modularity_by_year", export=export)

    fig = px.bar(
        net,
        x="year",
        y="reciprocity_share",
        title="Directed trade reciprocity share",
    )
    save_figure(fig, FIG / "eda_trade_reciprocity", export=export)

    lag = lagged_vote_align_coverage(master)
    fig = px.bar(lag, x="year", y="share_lag1", title="PPML: share of dyads with VoteAlign at t-1")
    save_figure(fig, FIG / "eda_lagged_vote_align_coverage", export=export)

    year = int(master["year"].max())
    edges = top_trade_edges_for_plot(qap, year, n=35)
    edge_labels = edges.apply(lambda r: f"{r['iso3_exporter']}→{r['iso3_importer']}", axis=1)
    fig = px.bar(
        x=edge_labels,
        y=edges["trade_weight"],
        title=f"Top export-reliance dyads ({year})",
        labels={"x": "Dyad", "y": "Trade weight"},
    )
    fig.update_layout(xaxis_tickangle=-45)
    save_figure(fig, FIG / f"eda_top_trade_weights_{year}", export=export)

    # Temporal: ideal point SD across countries by year
    ip_sd = unga.groupby("year")["ideal_point_fp"].agg(["mean", "std"]).reset_index()
    fig = px.line(ip_sd, x="year", y="std", title="Cross-country dispersion of IdealPointFP (σ)")
    save_figure(fig, FIG / "eda_idealpoint_cross_country_sd", export=export)

    major = ["USA", "CHN", "DEU", "BRA", "IND", "RUS", "GBR", "FRA"]
    majors = unga[unga["iso3"].isin(major) & unga["year"].between(y0, y1)]
    fig = px.line(
        majors,
        x="year",
        y="ideal_point_fp",
        color="iso3",
        title=f"IdealPointFP — major economies ({y0}–{y1})",
    )
    save_figure(fig, FIG / "eda_major_economies_idealpoints", export=export)

    from src.eda.run_graph_eda import run_graph_topology_eda  # noqa: E402

    graph_result = run_graph_topology_eda(config, export=export, save_figures=True)
    print("Graph topology EDA:", len(graph_result.tables), "tables,", len(graph_result.gephi), "Gephi files")

    print("Extended EDA written to", TAB, "and", FIG)


if __name__ == "__main__":
    main()
