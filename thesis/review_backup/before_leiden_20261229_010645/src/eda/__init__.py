"""Exploratory analysis helpers (Phase 2–3 preview)."""

from src.eda.community_stability import (
    community_crosstabs_for_year,
    core_periphery_coefficient,
    core_periphery_labels,
    louvain_partition,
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
    degree_ccdf_data,
    gini_coefficient,
    node_centrality_vote,
    node_centrality_wtn,
    prepare_work_df,
    symmetrized_trade_edges,
    trade_reciprocity_share,
)
from src.eda.hypothesis_eda import h1_modularity_trend, h2_political_homophily
from src.eda.network_preview import network_summary_by_year, top_trade_edges_for_plot
from src.eda.regression_diagnostics import (
    dyadic_spearman_table,
    fig_log_exports_vs_distance,
    fig_spearman_heatmap,
    fig_vote_align_vs_trade_weight,
    lagged_vote_align_coverage,
    language_collinearity_summary,
)
from src.eda.run_graph_eda import run_graph_topology_eda
from src.eda.samples import SAMPLE_IDS, get_sample, summarize_samples
from src.eda.weights import add_export_reliance, add_vote_align, enrich_master_features

__all__ = [
    "SAMPLE_IDS",
    "add_export_reliance",
    "add_vote_align",
    "enrich_master_features",
    "get_sample",
    "summarize_samples",
    "network_summary_by_year",
    "top_trade_edges_for_plot",
    "run_graph_topology_eda",
    "build_trade_digraph",
    "build_vote_graph",
    "temporal_nmi_same_network",
    "temporal_nmi_cross_network",
    "dyadic_spearman_table",
    "fig_log_exports_vs_distance",
    "fig_spearman_heatmap",
    "fig_vote_align_vs_trade_weight",
    "lagged_vote_align_coverage",
    "language_collinearity_summary",
]
