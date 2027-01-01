"""Annual and adjacent-year comparisons in Tables 10, 11 and 17.

The positional arguments still produce the original appendix CSV. With
--review-dir, also save the actual partitions, randomisation benchmarks and
a sensitivity check using paired rather than annual voting margins.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_mutual_info_score as ami,
    adjusted_rand_score as ari,
    normalized_mutual_info_score as nmi,
)
from sklearn.metrics.cluster import contingency_matrix, expected_mutual_information

if __package__:
    from .clusters import knn, paired_kappa, partitions, partitions_louvain, trade_nets, vote_sims, year_arrays
else:
    from clusters import knn, paired_kappa, partitions, partitions_louvain, trade_nets, vote_sims, year_arrays

REGIONS = Path(__file__).with_name("regions.csv")
EU_UK = set("AUT BEL BGR HRV CYP CZE DNK EST FIN FRA DEU GRC HUN IRL ITA LVA LTU LUX MLT NLD POL PRT ROU SVK SVN ESP SWE GBR".split())


def detect(year, method, gt, gv, runs, paired):
    countries, ballots, _, flows = year_arrays(year)
    find = partitions if method == "leiden" else partitions_louvain
    trade = trade_nets(flows)["trade intensity, size removed"]
    vote = vote_sims(ballots)[1]
    labels = pd.DataFrame(index=pd.Index(countries, name="iso3"))
    labels["trade"] = find(knn(trade), gt, runs, year)[0]
    labels["vote"] = find(knn(vote), gv, runs, year)[0]
    if paired:
        labels["paired"] = find(knn(paired_kappa(ballots)), gv, runs, year)[0]
    return labels


def annual_scores(panels, vote="vote"):
    rows = []
    for year, labels in sorted(panels.items()):
        row = dict(year=year, n=len(labels), c_trade=labels.trade.nunique(), c_vote=labels[vote].nunique())
        pairs = {"cross": (labels.trade, labels[vote])}
        if year - 1 in panels:
            prev = panels[year - 1]
            common = labels.index.intersection(prev.index)
            for name, col in [("trade", "trade"), ("vote", vote)]:
                pairs[name] = (labels.loc[common, col], prev.loc[common, col])
        for name, (a, b) in pairs.items():
            for metric, f in [("nmi", nmi), ("ari", ari), ("ami", ami)]:
                row[f"{name}_{metric}"] = f(a, b)
        rows.append(row)
    return pd.DataFrame(rows)


def shuffles(blocks, draws, seed):
    """One row per draw. Reuse the row in every year of a balanced comparison."""
    if draws < 1 or pd.isna(blocks).any():
        raise ValueError("Need a positive draw count and a region for every country")
    rng = np.random.default_rng(seed)
    blocks = np.asarray(blocks)
    indices = np.tile(np.arange(len(blocks)), (draws, 1))
    for block in np.unique(blocks):
        group = blocks == block
        indices[:, group] = rng.permuted(indices[:, group], axis=1)
    return indices


def shuffled_scores(a, b, indices):
    """Evaluate many shuffles at fixed group sizes, using arithmetic-mean AMI.

    Only the joint counts vary across draws. Both entropies and E[MI] under
    the usual unrestricted fixed-margins model stay constant, even when the
    actual permutations are geographically restricted.
    """
    n = len(a)
    _, i = np.unique(a, return_inverse=True)
    _, j = np.unique(b, return_inverse=True)
    counts = contingency_matrix(i, j)
    if counts.shape in [(1, 1), (n, n)]:
        return np.ones(len(indices)), np.ones(len(indices))
    # x log(x) = 0 at zero. H(A) + H(B) - H(A,B) is mutual information.
    x = np.arange(n + 1) / n
    h = -x * np.log(np.where(x > 0, x, 1))
    total = h[counts.sum(axis=0)].sum() + h[counts.sum(axis=1)].sum()
    null = expected_mutual_information(counts, n)
    cells = counts.shape[1] * i + j[indices]
    mi = np.array([total - h[np.bincount(row)].sum() for row in cells])
    return 2 * mi / total, (mi - null) / (total / 2 - null)


def benchmark(panels, countries, blocks, draws, seed, vote="vote"):
    """Compare the mean of year-specific AMIs with the same mean after each draw."""
    indices = shuffles(blocks, draws, seed)
    observed, random, random_nmi = [], [], []
    for frame in panels:
        x = frame.loc[countries, "trade"].to_numpy()
        y = frame.loc[countries, vote].to_numpy()
        observed.append(ami(x, y))
        nuls, adjs = shuffled_scores(x, y, indices)
        random.append(adjs)
        random_nmi.append(nuls)
    value = np.mean(observed)
    null = np.mean(random, axis=0)
    # Include ties up to roundoff and the observed labelling itself.
    exceed = np.count_nonzero(null >= value - 1e-12)
    return dict(n=len(countries), ami=value, shuffled_ami=null.mean(),
                difference=value - null.mean(), shuffled_nmi=np.mean(random_nmi),
                exceed=exceed, draws=draws, p=(1 + exceed) / (1 + draws))


def geography(panels, draws=999, vote="vote"):
    regions = pd.read_csv(REGIONS).set_index("iso3")
    regions["global"] = "World"
    rows = []
    for year, labels in sorted(panels.items()):
        for level in ["global", "region", "subregion"]:
            blocks = regions.loc[labels.index, level]
            result = benchmark([labels], labels.index, blocks, draws, year, vote)
            rows.append(dict(year=year, level=level, **result))

    frames = [panels[y] for y in range(2012, 2025)]
    common = sorted(set.intersection(*(set(f.index) for f in frames)))
    groups = regions.loc[common]
    pooled = []
    # Restrict already estimated partitions. No re-clustering after exclusions.
    for sample, countries in [("balanced", groups.index), ("no_eu_uk", groups.index.difference(EU_UK)),
                              *groups.groupby("region").groups.items()]:
        if sample == "Oceania":  # seven countries in the balanced panel
            continue
        levels = ["region", "subregion"] if sample in ("balanced", "no_eu_uk") else ["subregion"]
        for level in levels:
            blocks = groups.loc[countries, level]
            result = benchmark(frames, countries, blocks, draws, 42, vote)
            pooled.append(dict(sample=sample, level=level, **result))
    return pd.DataFrame(rows), pd.DataFrame(pooled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", nargs="?", choices=["leiden", "louvain"], default="leiden")
    parser.add_argument("gt", type=float, nargs="?", default=2.25)
    parser.add_argument("gv", type=float, nargs="?", default=2.75)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--review-dir", type=Path)
    parser.add_argument("--runs", type=int)
    parser.add_argument("--draws", type=int, default=9999)
    args = parser.parse_args()
    runs = args.runs if args.runs is not None else (100 if args.method == "leiden" else 5)
    if runs < 1 or args.draws < 1:
        parser.error("--runs and --draws must be positive")
    panels = {y: detect(y, args.method, args.gt, args.gv, runs, args.review_dir is not None)
              for y in range(2002, 2025)}
    scores = annual_scores(panels)
    print(scores.round(3).to_string(index=False))
    if args.out:
        scores.to_csv(args.out, index=False)
    dest = args.review_dir
    if dest:
        dest.mkdir(parents=True, exist_ok=True)
        pd.concat(panels, names=["year"]).to_csv(dest / "members.csv")
        for col, prefix in [("vote", ""), ("paired", "paired_")]:
            annual, pooled = geography(panels, args.draws, col)
            annual_scores(panels, col).to_csv(dest / f"{prefix}overlap.csv", index=False)
            annual.to_csv(dest / f"{prefix}shuffles.csv", index=False)
            pooled.to_csv(dest / f"{prefix}pooled.csv", index=False)


if __name__ == "__main__":
    main()
