"""Plotly figure builders for graph topology EDA (no file I/O)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def fig_degree_ccdf_loglog(
    ccdf_wtn_out: pd.DataFrame,
    ccdf_wtn_in: pd.DataFrame,
    ccdf_un: pd.DataFrame,
    year: int,
) -> go.Figure:
    fig = go.Figure()
    if len(ccdf_wtn_out):
        fig.add_trace(
            go.Scatter(
                x=ccdf_wtn_out["out_degree"],
                y=ccdf_wtn_out["ccdf"],
                mode="lines+markers",
                name="WTN out-degree",
            )
        )
    if len(ccdf_wtn_in):
        fig.add_trace(
            go.Scatter(
                x=ccdf_wtn_in["in_degree"],
                y=ccdf_wtn_in["ccdf"],
                mode="lines+markers",
                name="WTN in-degree",
            )
        )
    if len(ccdf_un):
        fig.add_trace(
            go.Scatter(
                x=ccdf_un["degree"],
                y=ccdf_un["ccdf"],
                mode="lines+markers",
                name="UN vote degree",
            )
        )
    fig.update_xaxes(type="log")
    fig.update_yaxes(type="log")
    fig.update_layout(title=f"Degree CCDF (log-log) — {year}", yaxis_title="CCDF")
    return fig


def fig_adjacency_heatmap(
    matrix: np.ndarray,
    labels: list[str],
    title: str,
) -> go.Figure:
    fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        color_continuous_scale="Blues",
        title=title,
    )
    fig.update_layout(xaxis_tickangle=-90, height=800, width=800)
    return fig


def ordered_adjacency_matrix(
    G,
    partition: dict,
    *,
    max_nodes: int = 80,
    weight_attr: str = "weight",
) -> tuple[np.ndarray, list[str]]:
    import networkx as nx

    nodes = list(G.nodes())
    if G.is_directed():
        strength = {n: G.out_degree(n, weight=weight_attr) for n in nodes}
    else:
        strength = {n: G.degree(n, weight=weight_attr) for n in nodes}
    nodes = sorted(nodes, key=lambda n: (partition.get(n, -1), -strength.get(n, 0)))
    if len(nodes) > max_nodes:
        nodes = nodes[:max_nodes]
    idx = {n: i for i, n in enumerate(nodes)}
    mat = np.zeros((len(nodes), len(nodes)))
    if isinstance(G, nx.DiGraph):
        for u, v, d in G.edges(data=True):
            if u in idx and v in idx:
                mat[idx[u], idx[v]] = float(d.get(weight_attr, 1))
    else:
        for u, v, d in G.edges(data=True):
            if u in idx and v in idx:
                mat[idx[u], idx[v]] = float(d.get(weight_attr, 1))
                mat[idx[v], idx[u]] = float(d.get(weight_attr, 1))
    return mat, nodes


def fig_top_betweenness(node_df: pd.DataFrame, year: int, network: str, k: int = 15) -> go.Figure:
    sub = node_df[node_df["year"] == year].nlargest(k, "betweenness")
    fig = px.bar(sub, x="iso3", y="betweenness", title=f"Top betweenness — {network} ({year})")
    fig.update_layout(xaxis_tickangle=-45)
    return fig


def fig_temporal_nmi(nmi_df: pd.DataFrame) -> go.Figure:
    plot = nmi_df.copy()
    plot["tau"] = plot["tau"].astype(str)
    fig = px.line(
        plot,
        x="year",
        y="nmi",
        color="network_type",
        line_dash="tau",
        markers=True,
        title="Temporal NMI (same network type only)",
    )
    return fig


def fig_temporal_cross_nmi(cross_df: pd.DataFrame) -> go.Figure:
    plot = cross_df.copy()
    if plot.empty:
        return go.Figure().update_layout(title="Cross-network NMI (trade vs vote, lead–lag) — no data")
    plot["tau"] = plot["tau"].astype(str)
    fig = px.line(
        plot,
        x="year",
        y="nmi",
        color="lag_spec",
        line_dash="tau",
        markers=True,
        title="Cross-network NMI (trade vs vote, lead–lag robustness)",
        labels={"lag_spec": "Lead specification", "nmi": "NMI"},
    )
    return fig


def fig_Q_wtn_time_series(louvain_q: pd.DataFrame) -> go.Figure:
    return px.line(louvain_q, x="year", y=["Q_wtn", "Q_un_primary"], title="Louvain modularity Q by year")


# --- Force-layout network plots (top-N subgraph) ---

_PLOTLY_QUALITATIVE = (
    px.colors.qualitative.Plotly
    + px.colors.qualitative.Set2
    + px.colors.qualitative.Pastel
)


def subgraph_top_nodes(G, partition: dict, max_nodes: int):
    """Induced subgraph on the top ``max_nodes`` by weighted degree/strength."""
    import networkx as nx

    if G.number_of_nodes() == 0:
        return G.copy()
    weight_attr = "weight"
    if G.is_directed():
        strength = {n: G.out_degree(n, weight=weight_attr) + G.in_degree(n, weight=weight_attr) for n in G}
    else:
        strength = {n: G.degree(n, weight=weight_attr) for n in G}
    ranked = sorted(G.nodes(), key=lambda n: strength.get(n, 0.0), reverse=True)
    keep = set(ranked[: max(1, int(max_nodes))])
    if G.is_directed():
        return G.subgraph(keep).copy()
    return G.subgraph(keep).copy()


def subgraph_stratified(G, partition: dict, max_nodes: int):
    """Sample up to ``max_nodes`` with proportional representation from each Louvain community."""
    import networkx as nx
    from collections import Counter

    if G.number_of_nodes() == 0:
        return G.copy()
    weight_attr = "weight"
    if G.is_directed():
        strength = {n: G.out_degree(n, weight=weight_attr) + G.in_degree(n, weight=weight_attr) for n in G}
    else:
        strength = {n: G.degree(n, weight=weight_attr) for n in G}

    by_comm: dict[int, list] = {}
    for n in G.nodes():
        c = partition.get(n, -1)
        by_comm.setdefault(c, []).append(n)
    comms = [c for c in by_comm if by_comm[c]]
    if not comms:
        return subgraph_top_nodes(G, partition, max_nodes)

    max_nodes = max(len(comms) * 2, int(max_nodes))
    total = sum(len(by_comm[c]) for c in comms)
    keep: set = set()
    for c in comms:
        share = len(by_comm[c]) / total
        n_take = max(2, int(round(share * max_nodes)))
        ranked = sorted(by_comm[c], key=lambda n: strength.get(n, 0.0), reverse=True)
        keep.update(ranked[:n_take])
    if len(keep) > max_nodes:
        ranked_all = sorted(keep, key=lambda n: strength.get(n, 0.0), reverse=True)
        keep = set(ranked_all[:max_nodes])
    return G.subgraph(keep).copy()


def spring_positions(G, *, seed: int = 42) -> dict:
    import networkx as nx

    if G.number_of_nodes() == 0:
        return {}
    return nx.spring_layout(G, weight="weight", seed=int(seed), dim=2)


def _node_strength(G, n) -> float:
    if G.is_directed():
        return float(G.out_degree(n, weight="weight") + G.in_degree(n, weight="weight"))
    return float(G.degree(n, weight="weight"))


def _betweenness_dict(G) -> dict:
    import networkx as nx

    if G.number_of_nodes() == 0:
        return {}
    if G.is_directed():
        return nx.betweenness_centrality(G, weight="weight")
    return nx.betweenness_centrality(G, weight="weight")


def _append_network_traces(
    fig: go.Figure,
    G,
    pos: dict,
    partition: dict,
    *,
    row: int | None = None,
    col: int | None = None,
    label_top_k: int = 15,
    betweenness: dict | None = None,
    showlegend: bool = True,
    plot_edge_min_quantile: float | None = 0.75,
) -> None:
    if G.number_of_nodes() == 0 or not pos:
        return
    weight_attr = "weight"
    weights = [float(d.get(weight_attr, 1.0)) for _, _, d in G.edges(data=True)]
    w_max = max(weights) if weights else 1.0
    edge_w_all = [float(d.get(weight_attr, 1.0)) for _, _, d in G.edges(data=True)]
    w_cut = float(np.quantile(edge_w_all, plot_edge_min_quantile)) if plot_edge_min_quantile and edge_w_all else 0.0
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    edge_w: list[float] = []
    for u, v, d in G.edges(data=True):
        w = float(d.get(weight_attr, 1.0))
        if plot_edge_min_quantile is not None and w < w_cut:
            continue
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_w.append(w)
    line_width = 0.3 + 2.5 * (np.array(edge_w) / w_max) if edge_w else []
    # Plotly needs one width per segment pair — use average width trace (single line trace)
    avg_w = float(np.mean(line_width)) if len(line_width) else 0.5
    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=avg_w, color="rgba(150,150,150,0.35)"),
        hoverinfo="skip",
        showlegend=False,
    )
    if row is not None and col is not None:
        fig.add_trace(edge_trace, row=row, col=col)
    else:
        fig.add_trace(edge_trace)

    bet = betweenness if betweenness is not None else _betweenness_dict(G)
    nodes = list(G.nodes())
    strengths = np.array([_node_strength(G, n) for n in nodes])
    s_max = float(strengths.max()) if len(strengths) else 1.0
    sizes = 8.0 + 22.0 * (strengths / s_max)

    comm_ids = sorted({partition.get(n, -1) for n in nodes})
    for i, cid in enumerate(comm_ids):
        sub_nodes = [n for n in nodes if partition.get(n, -1) == cid]
        color = _PLOTLY_QUALITATIVE[i % len(_PLOTLY_QUALITATIVE)]
        xs = [pos[n][0] for n in sub_nodes]
        ys = [pos[n][1] for n in sub_nodes]
        ns = [sizes[nodes.index(n)] for n in sub_nodes]
        hover = [f"{n}<br>community {partition.get(n, '?')}" for n in sub_nodes]
        node_trace = go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            name=f"Community {cid}",
            marker=dict(size=ns, color=color, line=dict(width=0.5, color="white")),
            text=hover,
            hoverinfo="text",
            showlegend=showlegend,
        )
        if row is not None and col is not None:
            fig.add_trace(node_trace, row=row, col=col)
        else:
            fig.add_trace(node_trace)

    if label_top_k > 0 and bet:
        top = sorted(nodes, key=lambda n: bet.get(n, 0.0), reverse=True)[:label_top_k]
        label_trace = go.Scatter(
            x=[pos[n][0] for n in top],
            y=[pos[n][1] for n in top],
            mode="text",
            text=top,
            textposition="top center",
            textfont=dict(size=9),
            hoverinfo="skip",
            showlegend=False,
        )
        if row is not None and col is not None:
            fig.add_trace(label_trace, row=row, col=col)
        else:
            fig.add_trace(label_trace)


def fig_force_network(
    G,
    pos: dict,
    partition: dict,
    title: str,
    *,
    label_top_k: int = 15,
    betweenness: dict | None = None,
) -> go.Figure:
    fig = go.Figure()
    _append_network_traces(
        fig,
        G,
        pos,
        partition,
        label_top_k=label_top_k,
        betweenness=betweenness,
        showlegend=True,
    )
    fig.update_layout(
        title=title,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, font=dict(size=9)),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1),
        margin=dict(l=20, r=20, t=50, b=60),
        height=520,
        width=520,
    )
    return fig


def fig_network_pair(
    G_wtn,
    G_vote,
    partition_wtn: dict,
    partition_vote: dict,
    year: int,
    *,
    max_nodes: int = 50,
    layout_seed: int = 42,
    label_top_k: int = 15,
    vote_edge_caption: str = "UN vote similarity",
    subgraph_mode: str = "stratified",
) -> go.Figure:
    from plotly.subplots import make_subplots

    pick = subgraph_stratified if subgraph_mode == "stratified" else subgraph_top_nodes
    sub_w = pick(G_wtn, partition_wtn, max_nodes)
    sub_v = pick(G_vote, partition_vote, max_nodes)
    pos_w = spring_positions(sub_w, seed=layout_seed)
    pos_v = spring_positions(sub_v, seed=layout_seed + 1)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"WTN (symmetrized export reliance, top {sub_w.number_of_nodes()} nodes)",
            f"{vote_edge_caption} (top {sub_v.number_of_nodes()} nodes)",
        ),
        horizontal_spacing=0.04,
    )
    _append_network_traces(
        fig,
        sub_w,
        pos_w,
        partition_wtn,
        row=1,
        col=1,
        label_top_k=label_top_k,
        showlegend=False,
    )
    _append_network_traces(
        fig,
        sub_v,
        pos_v,
        partition_vote,
        row=1,
        col=2,
        label_top_k=label_top_k,
        showlegend=False,
    )
    fig.update_layout(
        title=f"Network layout snapshots — {year} (Louvain communities, spring layout)",
        height=560,
        width=1100,
        margin=dict(l=20, r=20, t=80, b=40),
    )
    for col in (1, 2):
        fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, row=1, col=col)
        fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, row=1, col=col)
    return fig


def fig_un_vote_community_sizes(partition: dict, year: int) -> go.Figure:
    """Bar chart of Louvain community sizes on the UN vote network."""
    from collections import Counter

    counts = Counter(partition.values())
    ordered = sorted(counts.keys())
    df = pd.DataFrame(
        {"community": [str(c) for c in ordered], "n_countries": [counts[c] for c in ordered]}
    )
    fig = px.bar(
        df,
        x="community",
        y="n_countries",
        title=f"UN vote network — Louvain community sizes ({year})",
        labels={"community": "Community ID", "n_countries": "Countries"},
    )
    fig.update_layout(xaxis_type="category")
    return fig


def _append_scalar_network_traces(
    fig: go.Figure,
    G,
    pos: dict,
    node_values: dict,
    *,
    row: int | None = None,
    col: int | None = None,
    label_top_k: int = 15,
    colorscale: str = "RdBu",
    colorbar_title: str = "IdealPointFP",
) -> None:
    if G.number_of_nodes() == 0 or not pos:
        return
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for u, v, _d in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=0.4, color="rgba(150,150,150,0.35)"),
        hoverinfo="skip",
        showlegend=False,
    )
    if row is not None and col is not None:
        fig.add_trace(edge_trace, row=row, col=col)
    else:
        fig.add_trace(edge_trace)

    nodes = list(G.nodes())
    bet = _betweenness_dict(G)
    strengths = np.array([_node_strength(G, n) for n in nodes])
    s_max = float(strengths.max()) if len(strengths) else 1.0
    sizes = 8.0 + 22.0 * (strengths / s_max)
    vals = [float(node_values.get(n, np.nan)) for n in nodes]
    hover = [f"{n}<br>IdealPointFP: {node_values.get(n, 'n/a')}" for n in nodes]
    node_trace = go.Scatter(
        x=[pos[n][0] for n in nodes],
        y=[pos[n][1] for n in nodes],
        mode="markers",
        marker=dict(
            size=sizes,
            color=vals,
            colorscale=colorscale,
            colorbar=dict(title=colorbar_title),
            line=dict(width=0.5, color="white"),
            showscale=True,
        ),
        text=hover,
        hoverinfo="text",
        showlegend=False,
    )
    if row is not None and col is not None:
        fig.add_trace(node_trace, row=row, col=col)
    else:
        fig.add_trace(node_trace)

    if label_top_k > 0:
        top = sorted(nodes, key=lambda n: bet.get(n, 0.0), reverse=True)[:label_top_k]
        label_trace = go.Scatter(
            x=[pos[n][0] for n in top],
            y=[pos[n][1] for n in top],
            mode="text",
            text=top,
            textposition="top center",
            textfont=dict(size=9),
            hoverinfo="skip",
            showlegend=False,
        )
        if row is not None and col is not None:
            fig.add_trace(label_trace, row=row, col=col)
        else:
            fig.add_trace(label_trace)


def fig_force_network_idealpoint(
    G,
    pos: dict,
    ideal_points: dict,
    title: str,
    *,
    label_top_k: int = 15,
) -> go.Figure:
    """UN vote layout with nodes colored by UNGA IdealPointFP."""
    fig = go.Figure()
    _append_scalar_network_traces(
        fig,
        G,
        pos,
        ideal_points,
        label_top_k=label_top_k,
        colorbar_title="IdealPointFP",
    )
    fig.update_layout(
        title=title,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1),
        margin=dict(l=20, r=20, t=50, b=40),
        height=520,
        width=720,
    )
    return fig
