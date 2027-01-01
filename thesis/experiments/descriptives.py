"""Network descriptions, centralities, rank correlations and ideal-point dispersion.

Use the memberships from nmi_ari_appendix.py, indexed by country, not group number.
"""

import argparse
from pathlib import Path
import random
from zipfile import ZipFile

import igraph as ig
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_mutual_info_score as ami

from src.regressions.thesis.hs27 import aggregate
from .clusters import INTERIM, knn, paired_kappa, partitions, trade_intensity, vote_sims, year_arrays
from .nmi_ari_appendix import REGIONS, shuffles


def adjusted_r2(points, groups):
    """Adjusted R-squared for a regression on a full set of group indicators."""
    _, index = np.unique(groups, return_inverse=True)
    means = np.bincount(index, weights=points) / np.bincount(index)
    errors = points - means[index]
    n = len(points)
    return 1 - (errors @ errors / (n - len(means))) / points.var(ddof=1)


def network_stats(weights, labels, camp, seed, check_modularity=False):
    if not np.allclose(weights, weights.T, rtol=0, atol=1e-12):
        raise ValueError("The two-way similarity matrix must be symmetric")
    graph = ig.Graph.Weighted_Adjacency(weights.tolist(), mode="upper", loops=False)
    stats = dict(edges=graph.ecount(), degree=np.mean(graph.degree()), largest=max(graph.degree()),
                 clustering=graph.transitivity_avglocal_undirected(),
                 path=graph.average_path_length(), groups=labels.nunique(),
                 modularity=graph.modularity(labels.tolist(), weights="weight"),
                 crossing=sum(camp[i] != camp[j] for i, j in graph.get_edgelist()))
    ig.set_random_number_generator(random.Random(seed))
    clustering, modularity = [], []
    for draw in range(20):
        rewired = graph.copy()
        rewired.rewire(n=10 * graph.ecount())
        if rewired.degree() != graph.degree() or not rewired.is_simple():
            raise ValueError("Rewiring changed degrees or introduced loops or duplicate edges")
        clustering.append(rewired.transitivity_avglocal_undirected())
        if check_modularity and draw < 10:
            edges = np.asarray(rewired.get_adjacency().data)
            partition = partitions(edges, 1, 10, seed + draw)[0]
            modularity.append(rewired.modularity(partition.tolist()))
    stats["random_clustering"] = np.mean(clustering)
    if check_modularity:
        partition = partitions((weights > 0).astype(float), 1, 10, seed)[0]
        stats["unweighted_q"] = graph.modularity(partition.tolist())
        stats["max_random_q"] = max(modularity)
    ranks = pd.Series(graph.betweenness()).rank(ascending=False, method="min").astype(int)
    return stats, ranks.to_numpy()


def describe(year, members, regions, draws):
    countries, x, z, f = year_arrays(year)
    labels = members.loc[year].loc[countries]
    region = regions.loc[countries]
    size = len(countries)
    i, j = np.triu_indices(size, 1)
    total = f + f.T
    strength = total.sum(axis=1)
    rel = strength / strength.sum()
    score = vote_sims(x)[1]
    paired = paired_kappa(x)
    score_edges = knn(score)
    paired_edges = knn(paired)
    common = np.isfinite(x).astype(float)
    joint = (common @ common.T)[i, j]
    intensity = trade_intensity(f)
    # Exclude the diagonal before averaging. Round only for typesetting.
    centrality = pd.DataFrame(dict(iso3=countries, strength_share=rel, partners=(total > 0).sum(1),
                                   mean_score=(score.sum(1) - score.diagonal()) / (size - 1)))
    vec = np.abs(np.linalg.eigh(total)[1][:, -1])
    centrality["eigenvector"] = vec / vec.max()
    high = pd.Series(z, index=countries).groupby(labels.vote).mean().nlargest(3)
    camp = labels.vote.isin(high.index).to_numpy()
    result = dict(year=year, n=size, ballots=x.shape[1], min_common=int(joint.min()),
                  median_common=np.median(joint), min_score=score[i, j].min(),
                  below_minus_one=(score[i, j] < -1).sum(), undefined_kappa=np.isnan(paired[i, j]).sum(),
                  annual_only=((score_edges[i, j] > 0) & (paired_edges[i, j] == 0)).sum(),
                  paired_only=((score_edges[i, j] == 0) & (paired_edges[i, j] > 0)).sum(),
                  density=(f > 0).sum() / (size * (size - 1)),
                  partners=centrality.partners.mean(), gini=np.abs(rel[i] - rel[j]).sum() / size,
                  top_ten=np.sort(rel)[-10:].sum(), mean_score=score[i, j].mean(),
                  sd_score=score[i, j].std(), negative=(score[i, j] < 0).mean(),
                  strength_score_r=spearmanr(strength, centrality.mean_score).statistic,
                  camp=camp.sum(), expected_crossing=(camp[i] != camp[j]).mean(),
                  sd_points=z.std(), region_r2=adjusted_r2(z, region))
    for k, (name, edges) in enumerate([("trade", knn(intensity)), ("vote", score_edges)]):
        stats, rank = network_stats(edges, labels[name], camp, 2 * year + k, year == 2024)
        centrality[name + "_betweenness_rank"] = rank
        tab = pd.crosstab(labels[name], region)
        stats["modal_region"] = tab.max(axis=1).sum() / size
        stats["one_region"] = ((tab > 0).sum(axis=1) == 1).sum()
        stats["r2"] = adjusted_r2(z, labels[name])
        result.update({name + "_" + key: value for key, value in stats.items()})
    if year >= 2012:
        orders = shuffles(region, draws, year)
        shuffled = np.array([adjusted_r2(z, labels.trade.to_numpy()[p]) for p in orders])
        result["shuffled_r2"] = shuffled.mean()
        result["p_r2"] = (1 + (shuffled >= result["trade_r2"] - 1e-12).sum()) / (1 + draws)
    pairs = pd.DataFrame(dict(year=year, e=np.array(countries)[i], m=np.array(countries)[j],
                              intensity=intensity[i, j], score=score[i, j], D=np.abs(z[i] - z[j]),
                              same_region=region.to_numpy()[i] == region.to_numpy()[j]))
    pairs["decile"] = pd.qcut(pairs.score.rank(method="first"), 10, labels=False) + 1
    return result, centrality, pairs


def pair_summary(pairs, folder):
    cols = ["distw_harmonic", "contig", "comlang_off"]
    keys = ["iso3_o", "iso3_d"]
    static = pd.read_parquet(INTERIM / "gravity_dyad_static.parquet").set_index(keys)[cols]
    annual = pd.read_parquet(INTERIM / "gravity_dyad_year.parquet").set_index(["year", *keys])[cols]
    data = annual.reindex(pd.MultiIndex.from_frame(pairs[["year", "e", "m"]])).reset_index(drop=True)
    backup = static.reindex(pd.MultiIndex.from_frame(pairs[["e", "m"]])).reset_index(drop=True)
    pairs[cols] = data.fillna(backup)
    if pairs.isna().any().any():
        raise ValueError("Incomplete descriptive sample")
    stats = pairs.groupby("year")[["intensity", "score", "D", *cols]].corr("spearman")
    stats.groupby(level=1).mean().to_csv(folder / "rank_correlations.csv")
    pairs["high"] = pairs.intensity > 0
    pairs["km"] = pd.cut(pairs.distw_harmonic, np.arange(0, 22000, 1000), right=False)
    for by, name in [(["same_region", "decile"], "decile"), (["km"], "distance")]:
        pairs.groupby(by, observed=True).agg(n=("high", "size"), share=("high", "mean"),
                                             score=("score", "mean")).to_csv(folder / f"{name}.csv")


def revisions(archive, members):
    """Measure historical revisions with identical countries, votes and Leiden seeds."""
    current = pd.read_parquet(INTERIM / "baci_hs02_dyad_year.parquet")
    rows = []
    keys = ["iso3_exporter", "iso3_importer"]
    with ZipFile(archive) as data:
        with data.open("country_codes_V202501.csv") as file:
            codes = pd.read_csv(file, encoding="latin1").set_index("country_code").country_iso3
        for year in [2022, 2023]:
            with data.open(f"BACI_HS02_Y{year}_V202501.csv") as file:
                old = aggregate(file, codes, year).set_index(keys).exports_usd
            new = current.loc[current.year == year].set_index(keys).exports_usd
            labels = members.loc[year].sort_index()
            places = labels.index
            flows = old.unstack().reindex(index=places, columns=places).fillna(0).to_numpy()
            groups = partitions(knn(trade_intensity(flows)), 2.25, 100, year)[0]
            rows.append(dict(year=year, n=len(labels), flows_old=len(old), flows_new=len(new),
                             lost=len(old.index.difference(new.index)), added=len(new.index.difference(old.index)),
                             trade_ami=ami(groups, labels.trade), old_ami=ami(groups, labels.vote),
                             new_ami=ami(labels.trade, labels.vote)))
    return pd.DataFrame(rows)


def run(folder, draws, previous=None):
    members = pd.read_csv(folder / "members.csv").set_index(["year", "iso3"])
    if previous:
        revisions(previous, members).to_csv(folder / "revisions.csv", index=False)
    regions = pd.read_csv(REGIONS).set_index("iso3").region
    rows, frames = [], []
    for y in range(2002, 2025):
        stats, centrality, pairs = describe(y, members, regions, draws)
        rows.append(stats)
        if y >= 2012:
            frames.append(pairs)
        if y == 2024:
            centrality.to_csv(folder / "centrality.csv", index=False)
    pair_summary(pd.concat(frames, ignore_index=True), folder)
    pd.DataFrame(rows).to_csv(folder / "descriptives.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--draws", type=int, default=9999)
    parser.add_argument("--previous", type=Path, help="Optional archive BACI_HS02_V202501.zip")
    args = parser.parse_args()
    run(args.folder, args.draws, args.previous)
