"""Checks of the network comparison in Sections 3.3 and 3.4.1.

Run as python -m thesis.experiments.sensitivity FOLDER after producing
FOLDER/members.csv with the main settings in nmi_ari_appendix.py.
"""

import argparse
from itertools import product
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pyfixest as pf
from sklearn.metrics import adjusted_mutual_info_score as ami, normalized_mutual_info_score as nmi

from .clusters import INTERIM, knn, partitions, partitions_louvain, trade_nets, vote_sims, year_arrays
from .nmi_ari_appendix import REGIONS, benchmark, shuffled_scores, shuffles


def gravity_network(countries, flows, gravity):
    """Compare two-way flows with the sum of directed PPML fitted means."""
    i, j = np.where(~np.eye(len(countries), dtype=bool))
    codes = np.asarray(countries)
    pairs = pd.MultiIndex.from_arrays([codes[i], codes[j]], names=["e", "m"])
    frame = gravity.reindex(pairs).reset_index()
    if frame.isna().any().any():
        raise ValueError("Missing gravity controls in the network sample")
    frame["ld"] = np.log(frame.distw_harmonic)
    frame["v"] = flows[i, j] / 1e6
    fit = pf.fepois("v ~ ld + contig + comlang_off | e + m", data=frame, vcov="iid")
    if not fit.convergence or not fit.model_matrix.dependent.index.equals(frame.index):
        raise ValueError("Check the annual gravity fit and estimation sample")
    expected = np.zeros_like(flows, dtype=float)
    expected[i, j] = fit.predict(type="response")
    actual = (flows + flows.T) / 1e6
    predicted = expected + expected.T
    # (R - 1) / (R + 1), with R = actual / predicted. Ignore the diagonal.
    return (actual - predicted) / (actual + predicted + np.eye(len(countries)))


def resolution_grid(year, trade, vote):
    gammas = np.arange(1, 4.01, .25)
    t = {g: partitions(trade, g, 10, year)[0] for g in gammas}
    v = {g: partitions(vote, g, 10, year)[0] for g in gammas}
    return [dict(year=year, gt=gt, gv=gv, ami=ami(a, b), nmi=nmi(a, b))
            for (gt, a), (gv, b) in product(t.items(), v.items())]


def alternatives(year, countries, ballots, points, flows, region):
    """Hold the settings printed in Table 20 fixed, including its 20 starts."""
    trade = trade_nets(flows)
    intensity = trade["trade intensity, size removed"]
    reliance = trade["reliance, all ties (current)"]
    agreement, score, correlation = vote_sims(ballots)
    ideal = -np.abs(points[:, None] - points[None, :])
    # Stack ballots, retaining each year's coverage rule. Keep current nodes.
    years = [year_arrays(y) for y in range(year - 2, year + 1)]
    stacked = np.hstack([pd.DataFrame(x, index=c).reindex(countries) for c, x, _, _ in years])
    settings = [
        ("ten", 2.25, 2.75, 10, intensity, score),
        ("five", 1.75, 2, 5, intensity, score),
        ("eight", 2.25, 2.75, 8, intensity, score),
        ("fifteen", 2.75, 3, 15, intensity, score),
        ("twenty", 2.75, 1.75, 20, intensity, score),
        ("agreement", 2, 3, 10, intensity, agreement),
        ("correlation", 2.25, 1.5, 10, intensity, correlation),
        ("ideal", 3.5, .25, 10, intensity, ideal),
        ("three years", 2, 2.75, 10, intensity, vote_sims(stacked)[1]),
        ("reliance", 1.25, 3.75, 10, reliance, score),
    ]
    indices = shuffles(region, 999, year)
    rows = []
    for name, gt, gv, k, t, v in settings:
        a = partitions(knn(t, k), gt, 20, year)[0]
        b = partitions(knn(v, k), gv, 20, year)[0]
        rows.append(dict(year=year, name=name, gt=gt, gv=gv, ct=len(set(a)), cv=len(set(b)),
                         ami=ami(a, b), nmi=nmi(a, b), region=shuffled_scores(a, b, indices)[1].mean()))
    return rows


def reliability(year, labels, trade, vote, ballots):
    record = dict(year=year)
    for name, edges, g in [("trade", trade, 2.25), ("vote", vote, 2.75)]:
        repeat = partitions(edges, g, 100, year + 100)[0]
        previous = partitions_louvain(edges, g, 5, year)[0]
        record[name + "_repeat"] = ami(labels[name], repeat)
        record[name + "_louvain"] = ami(labels[name], previous)
        graph = nx.from_numpy_array(edges)
        record[name + "_disconnected"] = sum(
            not nx.is_connected(graph.subgraph(np.flatnonzero(previous == i))) for i in set(previous))
    rng = np.random.default_rng(year)
    scores = []
    for repeat in range(20):
        order = rng.permutation(ballots.shape[1])
        halves = []
        for h in (0, 1):
            sub = ballots[:, order[h::2]]
            w = knn(vote_sims(sub)[1])
            halves.append(partitions(w, 2.75, 5, year * 100 + repeat * 2 + h)[0])
        scores.append(ami(*halves))
    record["split"] = np.mean(scores)
    record["split_sd"] = np.std(scores)
    return record


def timing(panels, balanced):
    """Within 2012–24, compare trade in t to voting in t + offset."""
    records = []
    for offset in range(-5, 6):
        for year, current in panels.items():
            if year + offset not in panels:
                continue
            other = panels[year + offset]
            shared = current.index.intersection(other.index)
            records.append(dict(year=year, offset=offset, n=len(shared),
                                ami=ami(current.loc[shared, "trade"], other.loc[shared, "vote"]),
                                balanced=ami(current.loc[balanced, "trade"], other.loc[balanced, "vote"])))
    return pd.DataFrame(records)


def run(folder, draws):
    members = pd.read_csv(folder / "members.csv").set_index(["year", "iso3"])
    groups = pd.read_csv(REGIONS).set_index("iso3")
    keys = ["iso3_o", "iso3_d"]
    cols = ["distw_harmonic", "contig", "comlang_off"]
    latest = pd.read_parquet(INTERIM / "gravity_dyad_static.parquet").set_index(keys)[cols]
    annual = pd.read_parquet(INTERIM / "gravity_dyad_year.parquet").set_index(["year", *keys])[cols]
    panels, reliability_rows, grid, variants = {}, [], [], []
    for year in range(2012, 2025):
        codes, x, z, flows = year_arrays(year)
        labels = members.loc[year].loc[codes].copy()
        geo = annual.loc[year].reindex(latest.index).fillna(latest) if year <= 2021 else latest
        residual = gravity_network(codes, flows, geo)
        labels["gravity"] = partitions(knn(residual), 2.25, 100, year)[0]
        score = vote_sims(x)[1]
        labels["ties"] = partitions(knn(score, include_ties=True), 2.75, 100, year)[0]
        panels[year] = labels
        trade = knn(trade_nets(flows)["trade intensity, size removed"])
        vote = knn(score)
        grid.extend(resolution_grid(year, trade, vote))
        variants.extend(alternatives(year, codes, x, z, flows, groups.loc[codes, "region"]))
        reliability_rows.append(reliability(year, labels, trade, vote, x))
        print(f"Completed {year}", flush=True)

    common = sorted(set.intersection(*(set(f.index) for f in panels.values())))
    pools = []
    for name in ("gravity", "ties"):
        frames = [f.assign(trade=f.gravity) if name == "gravity" else f.assign(vote=f.ties)
                  for f in panels.values()]
        for level in ("region", "subregion"):
            stats = benchmark(frames, common, groups.loc[common, level], draws, 42)
            pools.append(dict(sample=name, level=level, **stats))
    pd.DataFrame(pools).to_csv(folder / "sensitivity_pooled.csv", index=False)
    timing(panels, common).to_csv(folder / "timing.csv", index=False)
    pd.concat(panels, names=["year"]).to_csv(folder / "sensitivity_members.csv")
    pd.DataFrame(reliability_rows).to_csv(folder / "reliability.csv", index=False)
    pd.DataFrame(grid).to_csv(folder / "grid.csv", index=False)
    pd.DataFrame(variants).to_csv(folder / "alternatives.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--draws", type=int, default=9999)
    args = parser.parse_args()
    run(args.folder, args.draws)
