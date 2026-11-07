"""Orchestrate full graph topology EDA pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.io_utils import (
    load_config,
    political_column,
    project_root,
    resolve_path,
    vote_graph_weight_col,
    vote_min_quantile,
)
from src.eda.community_stability import (
    community_crosstabs_for_year,
    core_periphery_coefficient,
    core_periphery_labels,
    nmi_core_vs_periphery,
    node_community_table,
    partitions_by_year,
    temporal_nmi_same_network,
    temporal_nmi_cross_network,
)
from src.eda.graph_topology import (
    attach_ideal_points,
    build_trade_digraph,
    build_trade_symmetrized_graph,
    build_vote_graph,
    cross_graph_spearman,
    degree_ccdf_data,
    node_centrality_vote,
    node_centrality_wtn,
    prepare_work_df,
    trade_topology_row,
    vote_topology_row,
)
from src.eda.graph_topology_figures import (
    fig_adjacency_heatmap,
    fig_degree_ccdf_loglog,
    fig_Q_wtn_time_series,
    fig_temporal_nmi,
    fig_temporal_cross_nmi,
    fig_top_betweenness,
    ordered_adjacency_matrix,
)
from src.eda.hypothesis_eda import h1_modularity_trend, h2_political_homophily
from src.eda.network_layout_plots import run_network_layout_figures, _network_plot_settings
from src.eda.weights import enrich_master_features
from src.visualization.gephi_export import louvain_partitions_to_frame, run_gephi_export
from src.visualization.plotly_eda import PlotlyExportSettings, save_figure

logger = logging.getLogger("untradenet.graph_eda")


@dataclass
class GraphEdaResult:
    tables: dict[str, Path] = field(default_factory=dict)
    figures: dict[str, Path] = field(default_factory=dict)
    gephi: dict[str, Path] = field(default_factory=dict)


def _graph_config(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("graphs", {})


def topology_summary_extended(
    df: pd.DataFrame,
    unga: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    gc = _graph_config(config)
    vote_q = vote_min_quantile(config)
    pol_col = political_column(config)
    vote_wcol = vote_graph_weight_col(config)
    work = prepare_work_df(df, political_col=pol_col)
    years = sorted(int(y) for y in work["year"].unique())
    legacy = network_summary_by_year(
        df,
        vote_min_quantile_primary=vote_q,
        include_full_vote_metrics=(vote_q > 0.0),
        vote_weight_col=vote_wcol,
        political_col=pol_col,
    )
    _, _, louvain_q = partitions_by_year(
        df,
        years,
        random_state=int(gc.get("louvain_random_state", 42)),
        vote_min_quantile=vote_q,
        vote_weight_col=vote_wcol,
        political_col=pol_col,
    )
    cp_q = float(gc.get("core_periphery", {}).get("trade_core_quantile", 0.75))
    rows = []
    for year in years:
        uy = unga[unga["year"] == year]
        sub_y = work[work["year"] == year]
        Gd = build_trade_digraph(work, year)
        Gu_wtn = build_trade_symmetrized_graph(work, year)
        Gu_v = build_vote_graph(work, year, min_quantile=vote_q, weight_col=vote_wcol)
        attach_ideal_points(Gu_wtn, uy)
        tr = trade_topology_row(Gd, Gu_wtn, sub_y, year)
        vr = {f"vote_topo_{k}": v for k, v in vote_topology_row(Gu_v, year).items() if k != "year"}
        n_overlap, spear = cross_graph_spearman(Gd, Gu_v)
        core_lab = core_periphery_labels(Gd, cp_q)
        tr.update(
            {
                "trade_core_periphery_coef": core_periphery_coefficient(Gd, core_lab),
                "n_nodes_overlap": n_overlap,
                "spearman_strength_trade_vs_vote": spear,
            }
        )
        tr.update(vr)
        rows.append(tr)
    ext = pd.DataFrame(rows)
    out = legacy.merge(ext, on="year", how="left")
    return out.merge(louvain_q, on="year", how="left")


def run_graph_topology_eda(
    config: dict[str, Any] | None = None,
    *,
    export: PlotlyExportSettings | None = None,
    save_figures: bool = True,
) -> GraphEdaResult:
    if config is None:
        config = load_config(Path(__file__).resolve().parents[2] / "config" / "analysis.yaml")

    gc = _graph_config(config)
    root = project_root(config)
    interim = resolve_path(config, "interim")
    tab = resolve_path(config, "reports_tables")
    fig_dir = resolve_path(config, "reports_figures")
    tab.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    master = enrich_master_features(pd.read_parquet(interim / "master_dyad_year.parquet"))
    unga = pd.read_parquet(interim / "unga_country_year.parquet")
    pol_col = political_column(config)
    vote_wcol = vote_graph_weight_col(config)
    work = prepare_work_df(master, political_col=pol_col)
    years = sorted(int(y) for y in work["year"].unique())
    rs = int(gc.get("louvain_random_state", 42))
    vote_q = vote_min_quantile(config)
    taus = list(gc.get("temporal_nmi_tau", [1, 2, 3]))
    cross_taus = list(gc.get("temporal_cross_nmi_tau", taus))
    cross_bidir = bool(gc.get("cross_nmi_bidirectional", False))
    cp_q = float(gc.get("core_periphery", {}).get("trade_core_quantile", 0.75))
    max_heat = int(gc.get("topology", {}).get("heatmap_max_nodes", 80))
    top_k = int(gc.get("topology", {}).get("top_k_nodes", 15))

    result = GraphEdaResult()

    wtn_parts, vote_parts, louvain_q = partitions_by_year(
        master,
        years,
        random_state=rs,
        vote_min_quantile=vote_q,
        vote_weight_col=vote_wcol,
        political_col=pol_col,
    )
    p_q = tab / "eda_louvain_q_by_year.csv"
    louvain_q.to_csv(p_q, index=False)
    result.tables["louvain_q"] = p_q

    topo = topology_summary_extended(master, unga, config)
    p_topo = tab / "eda_graph_topology_by_year.csv"
    topo.to_csv(p_topo, index=False)
    result.tables["topology_by_year"] = p_topo

    nmi_trade = temporal_nmi_same_network(wtn_parts, years, taus, "wtn")
    nmi_vote = temporal_nmi_same_network(vote_parts, years, taus, "un_vote")
    nmi_all = pd.concat([nmi_trade, nmi_vote], ignore_index=True)
    p_nmi = tab / "eda_temporal_nmi_same_network.csv"
    nmi_all.to_csv(p_nmi, index=False)
    result.tables["temporal_nmi"] = p_nmi

    nmi_cross = temporal_nmi_cross_network(
        wtn_parts, vote_parts, years, cross_taus, bidirectional=cross_bidir
    )
    p_cross = tab / "eda_temporal_cross_nmi.csv"
    nmi_cross.to_csv(p_cross, index=False)
    result.tables["temporal_cross_nmi"] = p_cross

    nmi_cp = nmi_core_vs_periphery(wtn_parts, master, years, core_quantile=cp_q)
    p_cp = tab / "eda_nmi_core_vs_periphery_wtn.csv"
    nmi_cp.to_csv(p_cp, index=False)
    result.tables["nmi_core_periphery"] = p_cp

    h1 = h1_modularity_trend(louvain_q, break_year=int(gc.get("hypothesis", {}).get("h1_break_year", 2018)))
    p_h1 = tab / "eda_h1_modularity_trend.csv"
    h1.to_csv(p_h1, index=False)
    result.tables["h1"] = p_h1

    h2 = h2_political_homophily(master, unga, years)
    p_h2 = tab / "eda_h2_political_homophily_by_year.csv"
    h2.to_csv(p_h2, index=False)
    result.tables["h2"] = p_h2

    node_wtn_all = []
    node_vote_all = []
    for year in years:
        Gd = build_trade_digraph(work, year)
        Gu_w = build_trade_symmetrized_graph(work, year)
        Gu_v = build_vote_graph(work, year, min_quantile=vote_q, weight_col=vote_wcol)
        nw = node_centrality_wtn(Gd, Gu_w, wtn_parts[year], year)
        nv = node_centrality_vote(Gu_v, vote_parts[year], year)
        nw.to_csv(tab / f"eda_wtn_node_centrality_{year}.csv", index=False)
        nv.to_csv(tab / f"eda_un_vote_node_centrality_{year}.csv", index=False)
        nw.nlargest(top_k, "betweenness").to_csv(tab / f"eda_top_betweenness_wtn_{year}.csv", index=False)
        nv.nlargest(top_k, "betweenness").to_csv(tab / f"eda_top_betweenness_un_{year}.csv", index=False)
        node_wtn_all.append(nw)
        node_vote_all.append(nv)

        ccdf_o = degree_ccdf_data(Gd, directed_kind="out")
        ccdf_i = degree_ccdf_data(Gd, directed_kind="in")
        ccdf_u = degree_ccdf_data(Gu_v)
        ccdf_o.to_csv(tab / f"eda_degree_ccdf_wtn_out_{year}.csv", index=False)
        ccdf_u.to_csv(tab / f"eda_degree_ccdf_un_{year}.csv", index=False)

        uy = unga[unga["year"] == year]
        ctabs = community_crosstabs_for_year(
            nw.rename(columns={"louvain_community": "louvain_community_wtn"}),
            nv.rename(columns={"louvain_community": "louvain_community_un"}),
            uy,
            year,
        )
        for key, ctab in ctabs.items():
            p = tab / f"eda_crosstab_{key}_{year}.csv"
            ctab.to_csv(p)
            result.tables[f"crosstab_{key}_{year}"] = p

        mat_w, labels_w = ordered_adjacency_matrix(Gu_w, wtn_parts[year], max_nodes=max_heat)
        mat_v, labels_v = ordered_adjacency_matrix(Gu_v, vote_parts[year], max_nodes=max_heat)

        if save_figures and export:
            f_ccdf = fig_degree_ccdf_loglog(ccdf_o, ccdf_i, ccdf_u, year)
            paths = save_figure(f_ccdf, fig_dir / f"eda_degree_ccdf_{year}", export=export)
            result.figures[f"degree_ccdf_{year}"] = paths.get("html") or fig_dir / f"eda_degree_ccdf_{year}.html"

            f_hm_w = fig_adjacency_heatmap(mat_w, labels_w, f"WTN sym adjacency (Louvain order) {year}")
            save_figure(f_hm_w, fig_dir / f"eda_heatmap_wtn_{year}", export=export)
            f_hm_v = fig_adjacency_heatmap(mat_v, labels_v, f"UN vote adjacency (Louvain order) {year}")
            save_figure(f_hm_v, fig_dir / f"eda_heatmap_un_{year}", export=export)

            save_figure(fig_top_betweenness(nw, year, "WTN", top_k), fig_dir / f"eda_betweenness_wtn_{year}", export=export)
            save_figure(fig_top_betweenness(nv, year, "UN", top_k), fig_dir / f"eda_betweenness_un_{year}", export=export)

    node_wtn = pd.concat(node_wtn_all, ignore_index=True)
    node_vote = pd.concat(node_vote_all, ignore_index=True)
    node_wtn.to_csv(tab / "eda_wtn_node_centrality_all.csv", index=False)
    node_vote.to_csv(tab / "eda_un_vote_node_centrality_all.csv", index=False)

    comm_nodes = node_community_table(wtn_parts, vote_parts, unga)
    comm_nodes.to_csv(tab / "eda_node_community_by_year.csv", index=False)
    result.tables["node_community"] = tab / "eda_node_community_by_year.csv"

    parts_df = louvain_partitions_to_frame(wtn_parts, vote_parts, louvain_q)
    result.gephi = run_gephi_export(config, partitions=parts_df, years=years)

    if save_figures and export:
        save_figure(fig_temporal_nmi(nmi_all), fig_dir / "eda_temporal_nmi", export=export)
        save_figure(fig_temporal_cross_nmi(nmi_cross), fig_dir / "eda_temporal_cross_nmi", export=export)
        save_figure(fig_Q_wtn_time_series(louvain_q), fig_dir / "eda_louvain_q_timeseries", export=export)
        plot_years = [y for y in _network_plot_settings(config)["years"] if y in years]
        layout_paths = run_network_layout_figures(
            master,
            wtn_parts,
            vote_parts,
            plot_years,
            config,
            unga=unga,
            export=export,
            fig_dir=fig_dir,
        )
        for key, path in layout_paths.items():
            result.figures[f"network_{key}"] = path

    logger.info("Graph topology EDA complete: %d tables, %d figures", len(result.tables), len(result.figures))
    return result
