"""Tests for force-layout network figure builders."""

from __future__ import annotations

import networkx as nx

from src.eda.graph_topology_figures import (
    fig_force_network,
    spring_positions,
    subgraph_top_nodes,
)


def test_subgraph_top_nodes_respects_max():
    G = nx.Graph()
    for i in range(10):
        G.add_node(f"N{i}")
        G.add_edge(f"N{i}", f"N{(i + 1) % 10}", weight=float(i + 1))
    part = {f"N{i}": i % 3 for i in range(10)}
    sub = subgraph_top_nodes(G, part, max_nodes=4)
    assert sub.number_of_nodes() == 4


def test_fig_force_network_has_traces():
    G = nx.karate_club_graph()
    part = {n: 0 if n < 17 else 1 for n in G.nodes()}
    pos = spring_positions(G, seed=0)
    fig = fig_force_network(G, pos, part, "Test network", label_top_k=3)
    assert len(fig.data) >= 2


def test_fig_un_vote_community_sizes():
    from src.eda.graph_topology_figures import fig_un_vote_community_sizes

    part = {"A": 0, "B": 0, "C": 1, "D": 1, "E": 2}
    fig = fig_un_vote_community_sizes(part, 2024)
    assert len(fig.data) >= 1
