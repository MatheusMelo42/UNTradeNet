"""Export force-layout network figures for trade and vote graphs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data.io_utils import load_config, logger, resolve_path, political_column, vote_graph_weight_col, vote_min_quantile
from src.eda.community_stability import partitions_by_year
from src.eda.graph_topology import (
    build_trade_symmetrized_graph,
    build_vote_graph,
    node_centrality_vote,
    prepare_work_df,
)
from src.eda.graph_topology_figures import (
    fig_adjacency_heatmap,
    fig_force_network,
    fig_force_network_idealpoint,
    fig_network_pair,
    fig_top_betweenness,
    fig_un_vote_community_sizes,
    ordered_adjacency_matrix,
    spring_positions,
    subgraph_top_nodes,
    subgraph_stratified,
)
from src.features.weights import enrich_master_features
from src.visualization.plotly_eda import PlotlyExportSettings, export_settings_from_config, save_figure


def _network_plot_settings(config: dict[str, Any]) -> dict[str, Any]:
    defaults = {
        "years": [2012, 2024],
        "max_nodes": 50,
        "layout_seed": 42,
        "label_top_betweenness": 15,
        "subgraph_mode": "stratified",
        "plot_edge_min_quantile": 0.75,
    }
    block = dict(config.get("graphs", {}).get("network_plots", {}))
    out = {**defaults, **block}
    out["years"] = [int(y) for y in out["years"]]
    return out


def run_network_layout_figures(
    master: pd.DataFrame,
    wtn_parts: dict[int, dict],
    vote_parts: dict[int, dict],
    years: list[int],
    config: dict[str, Any],
    *,
    unga: pd.DataFrame | None = None,
    export: PlotlyExportSettings | None = None,
    fig_dir: Path | None = None,
) -> dict[str, Path]:
    """Build and save WTN / vote layout plots and side-by-side composites."""
    if export is None:
        export = export_settings_from_config(config)
    if fig_dir is None:
        fig_dir = resolve_path(config, "reports_figures")

    opts = _network_plot_settings(config)
    max_nodes = int(opts["max_nodes"])
    layout_seed = int(opts["layout_seed"])
    label_k = int(opts["label_top_betweenness"])
    subgraph_mode = str(opts.get("subgraph_mode", "stratified"))
    pick_sub = subgraph_stratified if subgraph_mode == "stratified" else subgraph_top_nodes
    max_heat = int(config.get("graphs", {}).get("topology", {}).get("heatmap_max_nodes", 80))
    top_k = int(config.get("graphs", {}).get("topology", {}).get("top_k_nodes", 15))
    vote_q = vote_min_quantile(config)
    vote_wcol = vote_graph_weight_col(config)
    if vote_q <= 0.0:
        vote_caption = f"UN vote similarity (full graph, {vote_wcol})"
    else:
        vote_caption = f"UN vote similarity ({vote_wcol} ≥ P{int(round(vote_q * 100))})"

    work = prepare_work_df(master, political_col=political_column(config))
    paths: dict[str, Path] = {}

    for year in years:
        if year not in wtn_parts or year not in vote_parts:
            logger.warning("Skipping network plot for %s: missing partitions", year)
            continue
        pw = wtn_parts[year]
        pv = vote_parts[year]
        Gu_w = build_trade_symmetrized_graph(work, year)
        Gu_v = build_vote_graph(work, year, min_quantile=vote_q, weight_col=vote_wcol)

        pair = fig_network_pair(
            Gu_w,
            Gu_v,
            pw,
            pv,
            year,
            max_nodes=max_nodes,
            layout_seed=layout_seed,
            label_top_k=label_k,
            vote_edge_caption=vote_caption,
            subgraph_mode=subgraph_mode,
        )
        pair_paths = save_figure(pair, fig_dir / f"eda_network_pair_{year}", export=export)
        paths[f"pair_{year}"] = pair_paths.get("png") or fig_dir / f"eda_network_pair_{year}.html"

        sub_w = pick_sub(Gu_w, pw, max_nodes)
        sub_v = pick_sub(Gu_v, pv, max_nodes)
        pos_w = spring_positions(sub_w, seed=layout_seed)
        pos_v = spring_positions(sub_v, seed=layout_seed + 1)

        fw = fig_force_network(
            sub_w,
            pos_w,
            pw,
            f"WTN symmetrized export reliance — {year} (top {sub_w.number_of_nodes()} nodes)",
            label_top_k=label_k,
        )
        fv = fig_force_network(
            sub_v,
            pos_v,
            pv,
            f"UN vote network — {vote_caption}, top {sub_v.number_of_nodes()} nodes",
            label_top_k=label_k,
        )
        w_paths = save_figure(fw, fig_dir / f"eda_network_wtn_{year}", export=export)
        v_paths = save_figure(fv, fig_dir / f"eda_network_un_vote_{year}", export=export)
        paths[f"wtn_{year}"] = w_paths.get("png") or fig_dir / f"eda_network_wtn_{year}.html"
        paths[f"vote_{year}"] = v_paths.get("png") or fig_dir / f"eda_network_un_vote_{year}.html"

        comm_fig = fig_un_vote_community_sizes(pv, year)
        c_paths = save_figure(comm_fig, fig_dir / f"eda_un_vote_communities_{year}", export=export)
        paths[f"un_communities_{year}"] = c_paths.get("png") or fig_dir / f"eda_un_vote_communities_{year}.html"

        if unga is not None and "ideal_point_fp" in unga.columns:
            uy = unga[unga["year"] == year].set_index("iso3")["ideal_point_fp"].to_dict()
            fi = fig_force_network_idealpoint(
                sub_v,
                pos_v,
                uy,
                f"UN vote network — IdealPointFP coloring ({year}, top {sub_v.number_of_nodes()} nodes)",
                label_top_k=label_k,
            )
            i_paths = save_figure(fi, fig_dir / f"eda_network_un_vote_idealpoint_{year}", export=export)
            paths[f"vote_idealpoint_{year}"] = i_paths.get("png") or fig_dir / f"eda_network_un_vote_idealpoint_{year}.html"

        mat_v, labels_v = ordered_adjacency_matrix(Gu_v, pv, max_nodes=max_heat)
        hm = fig_adjacency_heatmap(mat_v, labels_v, f"UN vote adjacency (Louvain order) {year}")
        hm_paths = save_figure(hm, fig_dir / f"eda_heatmap_un_{year}", export=export)
        paths[f"heatmap_un_{year}"] = hm_paths.get("png") or fig_dir / f"eda_heatmap_un_{year}.html"

        nv = node_centrality_vote(Gu_v, pv, year)
        bt = fig_top_betweenness(nv, year, "UN", top_k)
        bt_paths = save_figure(bt, fig_dir / f"eda_betweenness_un_{year}", export=export)
        paths[f"betweenness_un_{year}"] = bt_paths.get("png") or fig_dir / f"eda_betweenness_un_{year}.html"

    logger.info("Network layout figures saved: %d outputs under %s", len(paths), fig_dir)
    return paths


def run_from_config(config: dict[str, Any] | None = None) -> dict[str, Path]:
    config = config or load_config()
    opts = _network_plot_settings(config)
    interim = resolve_path(config, "interim")
    master = enrich_master_features(pd.read_parquet(interim / "master_dyad_year.parquet"))
    unga_path = interim / "unga_country_year.parquet"
    unga = pd.read_parquet(unga_path) if unga_path.is_file() else None
    years_all = sorted(int(y) for y in master["year"].unique())
    rs = int(config.get("graphs", {}).get("louvain_random_state", 42))
    vote_q = vote_min_quantile(config)
    pol_col = political_column(config)
    vote_wcol = vote_graph_weight_col(config)
    plot_years = [y for y in opts["years"] if y in years_all]
    wtn_parts, vote_parts, _ = partitions_by_year(
        master,
        years_all,
        random_state=rs,
        vote_min_quantile=vote_q,
        vote_weight_col=vote_wcol,
        political_col=pol_col,
    )
    return run_network_layout_figures(
        master,
        wtn_parts,
        vote_parts,
        plot_years,
        config,
        unga=unga,
        export=export_settings_from_config(config),
    )
