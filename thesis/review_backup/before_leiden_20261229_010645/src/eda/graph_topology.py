"""Network builders and topology metrics (WTN + UN vote graphs)."""

from __future__ import annotations

from typing import Any

import networkx as nx
from networkx.exception import AmbiguousSolution
import numpy as np
import pandas as pd

from src.eda.samples import filter_qap_ready


def gini_coefficient(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    if np.allclose(x, 0):
        return 0.0
    x = np.sort(x)
    n = len(x)
    cum = np.cumsum(x)
    return float((2 * np.sum((np.arange(1, n + 1) * x)) - (n + 1) * cum[-1]) / (n * cum[-1]))


def symmetrized_trade_edges(df: pd.DataFrame) -> pd.DataFrame:
    a = df[["iso3_exporter", "iso3_importer", "trade_weight"]].copy()
    b = a.rename(columns={"iso3_exporter": "iso3_importer", "iso3_importer": "iso3_exporter"})
    both = pd.concat([a, b], ignore_index=True)
    return (
        both.groupby(["iso3_exporter", "iso3_importer"], observed=True)["trade_weight"]
        .mean()
        .reset_index()
    )


def build_trade_digraph(df: pd.DataFrame, year: int) -> nx.DiGraph:
    sub = df[df["year"] == year]
    G = nx.DiGraph()
    for _, r in sub.iterrows():
        G.add_edge(
            r["iso3_exporter"],
            r["iso3_importer"],
            weight=float(r["trade_weight"]),
        )
    return G


def build_trade_symmetrized_graph(df: pd.DataFrame, year: int) -> nx.Graph:
    sub = df[df["year"] == year]
    sym = symmetrized_trade_edges(sub)
    G = nx.Graph()
    for _, r in sym.iterrows():
        i, j = r["iso3_exporter"], r["iso3_importer"]
        if i != j:
            G.add_edge(i, j, weight=float(r["trade_weight"]))
    return G


def build_vote_graph(
    df: pd.DataFrame,
    year: int,
    *,
    min_quantile: float = 0.5,
    weight_col: str = "vote_align",
) -> nx.Graph:
    """
    Undirected UN vote-similarity graph for one year.

    Keeps dyads with ``weight_col >= quantile(min_quantile)`` on the year's dyad panel.
    ``min_quantile=0.0`` keeps all non-null dyads (full graph).
    """
    sub = df[(df["year"] == year) & df[weight_col].notna()].copy()
    if sub.empty:
        return nx.Graph()
    pairs = sub.drop_duplicates(subset=["iso3_a", "iso3_b"])
    if min_quantile > 0.0 and len(pairs):
        thr = float(pairs[weight_col].quantile(min_quantile))
        pairs = pairs[pairs[weight_col] >= thr]
    countries = sorted(set(pairs["iso3_a"]) | set(pairs["iso3_b"]))
    G = nx.Graph()
    G.add_nodes_from(countries)
    for _, r in pairs.iterrows():
        a, b = r["iso3_a"], r["iso3_b"]
        if a != b:
            G.add_edge(a, b, weight=float(r[weight_col]))
    return G


def vote_edge_threshold(
    df: pd.DataFrame, year: int, min_quantile: float, *, weight_col: str = "vote_align"
) -> float | None:
    """Cutoff used for ``min_quantile`` (None if full graph or empty)."""
    sub = df[(df["year"] == year) & df[weight_col].notna()]
    pairs = sub.drop_duplicates(subset=["iso3_a", "iso3_b"])
    if pairs.empty or min_quantile <= 0.0:
        return None
    return float(pairs[weight_col].quantile(min_quantile))


def attach_ideal_points(G: nx.Graph | nx.DiGraph, unga_year: pd.DataFrame) -> None:
    lookup = unga_year.set_index("iso3")["ideal_point_fp"].to_dict()
    for n in G.nodes():
        if n in lookup:
            G.nodes[n]["ideal_point_fp"] = float(lookup[n])


def trade_reciprocity_share(df: pd.DataFrame, year: int) -> float:
    sub = df[df["year"] == year][["iso3_exporter", "iso3_importer"]]
    pairs = set(zip(sub["iso3_exporter"], sub["iso3_importer"]))
    if not pairs:
        return float("nan")
    reciprocal = sum(1 for (i, j) in pairs if (j, i) in pairs)
    return reciprocal / len(pairs)


def _directed_density(G: nx.DiGraph) -> float:
    n = G.number_of_nodes()
    if n <= 1:
        return float("nan")
    return G.number_of_edges() / (n * (n - 1))


def _undirected_density(G: nx.Graph) -> float:
    n = G.number_of_nodes()
    if n <= 1:
        return float("nan")
    return 2 * G.number_of_edges() / (n * (n - 1))


def _largest_component_fraction(G: nx.Graph | nx.DiGraph, *, weak: bool = False) -> tuple[int, float]:
    if G.number_of_nodes() == 0:
        return 0, float("nan")
    if isinstance(G, nx.DiGraph):
        comps = list(nx.weakly_connected_components(G)) if weak else list(nx.strongly_connected_components(G))
    else:
        comps = list(nx.connected_components(G))
    if not comps:
        return 0, float("nan")
    largest = max(comps, key=len)
    return len(comps), len(largest) / G.number_of_nodes()


def _safe_assortativity(G: nx.Graph | nx.DiGraph, method: str = "degree") -> float:
    try:
        if method == "attribute" and isinstance(G, nx.Graph):
            if not any("ideal_point_fp" in G.nodes[n] for n in G.nodes()):
                return float("nan")
            return float(nx.attribute_assortativity_coefficient(G, "ideal_point_fp"))
        if isinstance(G, nx.DiGraph):
            return float(nx.degree_assortativity_coefficient(G))
        return float(nx.degree_assortativity_coefficient(G))
    except (ZeroDivisionError, nx.NetworkXError):
        return float("nan")


def _betweenness(G: nx.Graph | nx.DiGraph) -> dict[Any, float]:
    if G.number_of_nodes() == 0:
        return {}
    try:
        if isinstance(G, nx.DiGraph):
            return nx.betweenness_centrality(G, weight="dist", normalized=True)
        return nx.betweenness_centrality(G, weight="dist", normalized=True)
    except nx.NetworkXError:
        return {n: 0.0 for n in G.nodes()}


def _add_inverse_dist(G: nx.Graph | nx.DiGraph) -> None:
    for u, v, d in G.edges(data=True):
        w = max(float(d.get("weight", 1.0)), 1e-12)
        d["dist"] = 1.0 / w


def _eigenvector(G: nx.Graph | nx.DiGraph) -> dict[Any, float]:
    if G.number_of_nodes() == 0:
        return {}
    out: dict[Any, float] = {n: float("nan") for n in G.nodes()}
    if isinstance(G, nx.DiGraph):
        components = nx.weakly_connected_components(G)
    else:
        components = nx.connected_components(G)
    for nodes in components:
        sub = G.subgraph(nodes).copy()
        if sub.number_of_nodes() < 2:
            for n in sub.nodes():
                out[n] = 0.0
            continue
        if sub.number_of_nodes() < 3:
            val = 1.0 / sub.number_of_nodes()
            for n in sub.nodes():
                out[n] = val
            continue
        try:
            ev = nx.eigenvector_centrality(sub, max_iter=1000, weight="weight", tol=1e-06)
        except (nx.NetworkXError, AmbiguousSolution):
            ev = {n: float("nan") for n in sub.nodes()}
        out.update(ev)
    return out


def degree_ccdf_data(G: nx.Graph | nx.DiGraph, *, directed_kind: str = "out") -> pd.DataFrame:
    if isinstance(G, nx.DiGraph):
        deg = dict(G.out_degree()) if directed_kind == "out" else dict(G.in_degree())
        label = f"{directed_kind}_degree"
    else:
        deg = dict(G.degree())
        label = "degree"
    vals = np.array(list(deg.values()), dtype=float)
    if len(vals) == 0:
        return pd.DataFrame(columns=[label, "ccdf"])
    unique, counts = np.unique(vals, return_counts=True)
    ccdf = 1 - np.cumsum(counts) / counts.sum()
    return pd.DataFrame({label: unique, "ccdf": ccdf})


def trade_topology_row(
    Gd: nx.DiGraph,
    Gu: nx.Graph,
    df_year: pd.DataFrame,
    year: int,
) -> dict[str, Any]:
    _add_inverse_dist(Gd)
    _add_inverse_dist(Gu)
    out_s = np.array([d for _, d in Gd.out_degree(weight="weight")], dtype=float)
    in_s = np.array([d for _, d in Gd.in_degree(weight="weight")], dtype=float)
    wcc_n, wcc_frac = _largest_component_fraction(Gd, weak=True)
    scc_n, scc_frac = _largest_component_fraction(Gd, weak=False)
    try:
        clust = float(nx.average_clustering(Gd, weight="weight"))
    except ZeroDivisionError:
        clust = float("nan")
    try:
        recip_nx = float(nx.reciprocity(Gd))
    except (ZeroDivisionError, nx.NetworkXError):
        recip_nx = float("nan")
    return {
        "year": year,
        "trade_density_directed": _directed_density(Gd),
        "trade_reciprocity_nx": recip_nx,
        "trade_reciprocity_dyad_share": trade_reciprocity_share(df_year, year),
        "trade_avg_clustering_directed": clust,
        "trade_degree_assortativity": _safe_assortativity(Gd),
        "trade_wcc_count": wcc_n,
        "trade_largest_wcc_frac": wcc_frac,
        "trade_scc_count": scc_n,
        "trade_largest_scc_frac": scc_frac,
        "trade_out_strength_gini": gini_coefficient(out_s),
        "trade_mean_out_strength": float(np.mean(out_s)) if len(out_s) else float("nan"),
        "n_nodes_trade": Gd.number_of_nodes(),
        "n_edges_trade_directed": Gd.number_of_edges(),
    }


def vote_topology_row(Gu: nx.Graph, year: int) -> dict[str, Any]:
    _add_inverse_dist(Gu)
    strengths = np.array([d for _, d in Gu.degree(weight="weight")], dtype=float)
    _, wcc_frac = _largest_component_fraction(Gu)
    try:
        clust = float(nx.average_clustering(Gu, weight="weight"))
    except ZeroDivisionError:
        clust = float("nan")
    return {
        "year": year,
        "vote_density": _undirected_density(Gu),
        "vote_avg_clustering": clust,
        "vote_degree_assortativity": _safe_assortativity(Gu),
        "vote_strength_gini": gini_coefficient(strengths),
        "vote_largest_wcc_frac": wcc_frac,
        "n_nodes_vote": Gu.number_of_nodes(),
        "n_edges_vote": Gu.number_of_edges(),
    }


def node_centrality_wtn(
    Gd: nx.DiGraph,
    Gu: nx.Graph,
    partition: dict[Any, int] | None,
    year: int,
) -> pd.DataFrame:
    _add_inverse_dist(Gd)
    bet = _betweenness(Gd)
    ev = _eigenvector(Gd)
    rows = []
    for n in Gd.nodes():
        rows.append(
            {
                "iso3": n,
                "year": year,
                "in_degree": Gd.in_degree(n),
                "out_degree": Gd.out_degree(n),
                "in_strength": Gd.in_degree(n, weight="weight"),
                "out_strength": Gd.out_degree(n, weight="weight"),
                "betweenness": bet.get(n, float("nan")),
                "eigenvector": ev.get(n, float("nan")),
                "louvain_community": partition.get(n) if partition else None,
            }
        )
    return pd.DataFrame(rows)


def node_centrality_vote(
    Gu: nx.Graph,
    partition: dict[Any, int] | None,
    year: int,
) -> pd.DataFrame:
    _add_inverse_dist(Gu)
    bet = _betweenness(Gu)
    ev = _eigenvector(Gu)
    rows = []
    for n in Gu.nodes():
        rows.append(
            {
                "iso3": n,
                "year": year,
                "degree": Gu.degree(n),
                "strength": Gu.degree(n, weight="weight"),
                "betweenness": bet.get(n, float("nan")),
                "eigenvector": ev.get(n, float("nan")),
                "louvain_community": partition.get(n) if partition else None,
            }
        )
    return pd.DataFrame(rows)


def cross_graph_spearman(Gd: nx.DiGraph, Gu: nx.Graph) -> tuple[int, float]:
    overlap = set(Gd.nodes()) & set(Gu.nodes())
    if len(overlap) < 3:
        return len(overlap), float("nan")
    out_s = {n: Gd.out_degree(n, weight="weight") for n in overlap}
    vote_s = {n: Gu.degree(n, weight="weight") for n in overlap}
    a = pd.Series(out_s)
    b = pd.Series(vote_s)
    return len(overlap), float(a.corr(b, method="spearman"))


def prepare_work_df(df: pd.DataFrame, *, political_col: str = "vote_align") -> pd.DataFrame:
    try:
        return filter_qap_ready(df, political_col=political_col)
    except KeyError:
        return df.dropna(subset=["trade_weight", political_col])
