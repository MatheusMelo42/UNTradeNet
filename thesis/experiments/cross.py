"""Choose vote measure, trade network and both resolutions by cross-network AMI on 2002-2011; test on 2012-2024."""
import argparse
import itertools
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score as AMI, normalized_mutual_info_score as NMI

if __package__:
    from .clusters import centred, knn, partitions, trade_nets, vote_nets, vote_sims, year_arrays
else:
    from clusters import centred, knn, partitions, trade_nets, vote_nets, vote_sims, year_arrays

GAMMAS = np.arange(0.25, 4.01, 0.25)
RUNS = 10

def nets_for(y, folder=None):
    C, X, zz, F = year_arrays(y, folder)
    vn = vote_nets(X, zz); a, k, c = vote_sims(X)
    vn['kappa, 10 nearest'] = knn(np.nan_to_num(k)); vn['correlation, above median'] = centred(c)
    tn = trade_nets(F); tn['trade intensity, 10 nearest'] = knn(tn['trade intensity, size removed'])
    return C, X, zz, vn, tn

def one(y, folder=None):
    C, X, zz, vn, tn = nets_for(y, folder); P, meta = {}, []
    for side, nets in (('vote', vn), ('trade', tn)):
        for name, W in nets.items():
            for g in GAMMAS:
                best, al = partitions(W, g, RUNS, y); s = np.bincount(best)
                P[(side, name, g)] = best
                meta.append((y, side, name, g, int((s >= 3).sum()), float((s == 1).sum()/len(C)),
                             np.mean([AMI(al[i], al[j]) for i, j in itertools.combinations(range(min(RUNS, 10)), 2)])))
    return y, C, P, meta

def cross(job):
    """AMI and NMI of every vote setting against every trade setting, one year."""
    y, C, P = job
    vk = [k for k in P if k[0] == 'vote']; tk = [k for k in P if k[0] == 'trade']; cache = {}; A = np.zeros((len(vk), len(tk))); N = A.copy()
    for i, v in enumerate(vk):
        for j, t in enumerate(tk):
            key = (P[v].tobytes(), P[t].tobytes())
            if key not in cache: cache[key] = (AMI(P[v], P[t]), NMI(P[v], P[t]))
            A[i, j], N[i, j] = cache[key]
    return A, N

def training_grid(results):
    """Apply the three admissibility conditions to training-year averages only."""
    stats = pd.DataFrame([row for _, _, _, rows in results for row in rows],
                         columns="year side net gamma groups alone seed_stab".split())
    if set(stats.year) != set(range(2002, 2012)):
        raise ValueError("Training uses exactly 2002 to 2011")
    summary = stats.groupby(["side", "net", "gamma"])[["groups", "alone", "seed_stab"]].mean()
    keep = summary.query("groups >= 2 and alone <= 0.10 and seed_stab >= 0.80").index
    rows = []
    for v, t in itertools.product([s for s in keep if s[0] == "vote"],
                                  [s for s in keep if s[0] == "trade"]):
        score = np.mean([AMI(labels[v], labels[t]) for _, _, labels, _ in results])
        rows.append(dict(vote=v[1], gv=v[2], trade=t[1], gt=t[2], train=score))
    return summary, pd.DataFrame(rows).sort_values("train", ascending=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", help="Legacy CSV input folder")
    parser.add_argument("output", type=Path, nargs="?", default=Path("/tmp/exp"))
    parser.add_argument("--train-only", type=Path, help="Save the training grid here, then stop")
    args = parser.parse_args()
    folder = args.folder
    if args.train_only:
        args.train_only.mkdir(parents=True, exist_ok=True)
        with Pool(2) as workers:
            training = workers.map(partial(one, folder=folder), range(2002, 2012))
        summary, grid = training_grid(training)
        summary.to_csv(args.train_only / "training_filters.csv")
        grid.to_csv(args.train_only / "training_grid.csv", index=False)
        print(grid.head().to_string(index=False))
        raise SystemExit(0)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    pool = Pool(2)
    res = pool.map(partial(one, folder=folder), range(2002, 2025))
    M = pd.DataFrame([r for x in res for r in x[3]], columns='year side net gamma groups alone seed_stab'.split())
    Ms = M.assign(test=M.year >= 2012).groupby(['test', 'side', 'net', 'gamma'])[['groups', 'alone', 'seed_stab']].mean()
    C_ = pool.map(cross, [(y, C, P) for y, C, P, _ in res])
    vk = [k for k in res[0][2] if k[0] == 'vote']; tk = [k for k in res[0][2] if k[0] == 'trade']
    tr = slice(0, 10); te = slice(10, 23)
    A = np.stack([a for a, _ in C_]); N = np.stack([n for _, n in C_])
    np.savez(output / 'cross.npz', A=A, N=N); M.to_csv(output / 'cross_meta.csv', index=False)
    def info(k, test=False): return Ms.loc[(test, k[0], k[1], k[2])]
    rows = []
    for metric, S in (('AMI', A), ('NMI', N)):
        trainS = S[tr].mean(0)
        for floor in (2, 3, 4, 6, 8, 12):
            for limit in ((True,) if metric == 'AMI' else (True, False)):
                ok = lambda k: info(k).groups >= floor and (not limit or (info(k).alone <= .10 and info(k).seed_stab >= .8))
                iv = [i for i, k in enumerate(vk) if ok(k)]; it = [j for j, k in enumerate(tk) if ok(k)]
                if not iv or not it: continue
                sub = trainS[np.ix_(iv, it)]; i, j = np.unravel_index(sub.argmax(), sub.shape); i, j = iv[i], it[j]
                v, t = vk[i], tk[j]; mv, mt = info(v, True), info(t, True)
                # split-half reproducibility of the chosen vote setting and a shuffled-label benchmark, test years
                sh, null = [], []
                for n, y in enumerate(range(2012, 2025)):
                    P = res[10+n][2]; rng = np.random.default_rng(y)
                    null.append(np.quantile([AMI(rng.permutation(P[t]), P[v]) for _ in range(100)], .95))
                    if not v[1].startswith('ideal'):
                        Cn, X, zz, _, _ = nets_for(y, folder); o = rng.permutation(X.shape[1]); parts = []
                        for h in (0, 1):
                            Xh = X[:, o[h::2]]; vn = vote_nets(Xh, zz); a_, k_, c_ = vote_sims(Xh)
                            vn['kappa, 10 nearest'] = knn(np.nan_to_num(k_)); vn['correlation, above median'] = centred(c_)
                            parts.append(partitions(vn[v[1]], v[2], 3, h+1)[0])
                        sh.append(AMI(*parts))
                rows.append(dict(chosen_by=metric, min_groups=floor, limits=limit, vote=v[1], g_v=v[2], trade=t[1], g_t=t[2],
                    train=trainS[i, j], test_AMI=A[te, i, j].mean(), test_NMI=N[te, i, j].mean(), vote_groups=mv.groups, trade_groups=mt.groups,
                    vote_alone=mv.alone, trade_alone=mt.alone, vote_split_half=np.mean(sh) if sh else np.nan, shuffled95=np.mean(null)))
    R = pd.DataFrame(rows); R.to_csv(output / 'cross_selection.csv', index=False)
    pd.set_option('display.width', 250); print(R.round(2).to_string(index=False))
