"""Voting measures x network constructions: pick each network's resolution blind to the other."""
import sys, numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.metrics import adjusted_mutual_info_score as AMI, normalized_mutual_info_score as NMI
D = sys.argv[1]
T = pd.read_csv(D+'/trade_pairs.csv.gz'); V = pd.read_csv(D+'/votes.csv.gz'); I = pd.read_csv(D+'/ideal.csv.gz')
YEARS = range(2002, 2025); GAMMAS = np.arange(0.5, 3.01, 0.25); SEEDS = 10; K = 10

def louvain(B, rng):
    """Greedy modularity optimisation on a symmetric modularity matrix B."""
    n = len(B); members = np.arange(n); A = B
    while True:
        m = len(A); lab = np.arange(m); G = A.copy()          # G[i,c] = gain of i with community c
        moved_any = False
        for _ in range(100):
            moved = False
            for i in rng.permutation(m):
                c = lab[i]; g = G[i].copy(); g[c] -= A[i, i]
                d = int(np.argmax(g))
                if g[d] > g[c] + 1e-12:
                    G[:, c] -= A[:, i]; G[:, d] += A[:, i]; lab[i] = d; moved = moved_any = True
            if not moved: break
        if not moved_any: return members
        u, inv = np.unique(lab, return_inverse=True)
        members = inv[members]
        S = np.zeros((m, len(u))); S[np.arange(m), inv] = 1
        A = S.T @ A @ S

def modmat(W, g):
    """Signed modularity (Gomez et al. 2009); reduces to Newman-Girvan if W >= 0."""
    W = W.copy(); np.fill_diagonal(W, 0); B = np.zeros_like(W); tot = np.abs(W).sum()
    for s in (1, -1):
        P = np.clip(s*W, 0, None); k = P.sum(1); w = k.sum()
        if w > 0: B += s*(P - g*np.outer(k, k)/w)
    return B/tot

def knn(S, k=K):
    X = S.copy(); np.fill_diagonal(X, -np.inf)
    top = np.argsort(-X, 1)[:, :k]; M = np.zeros_like(S, bool); M[np.arange(len(S))[:, None], top] = True
    M |= M.T
    lo = X[np.isfinite(X)].min()
    return np.where(M, S - lo + 1e-9, 0.0)

def centred(S):
    off = ~np.eye(len(S), dtype=bool)
    return np.where(off, S - np.median(S[off]), 0.0)

def vote_sims(X):
    """X: countries x roll calls, 1 yes, .5 abstain, 0 no, nan absent."""
    H = [np.nan_to_num((X == v).astype(float)) for v in (0, .5, 1)]; M = (~np.isnan(X)).astype(float)
    vals = np.array([0, .5, 1]); Dm = np.abs(vals[:, None]-vals[None, :])
    dis = sum(Dm[a, b]*(H[a] @ H[b].T) for a in range(3) for b in range(3) if Dm[a, b])
    common = np.maximum(M @ M.T, 1); obs = dis/common
    p = np.stack([h.sum(1) for h in H], 1); p /= np.maximum(p.sum(1, keepdims=True), 1)
    exp = p @ Dm @ p.T
    agree = 1-obs; kappa = 1-obs/np.maximum(exp, 1e-6)
    R = np.where(M > 0, X - np.nanmean(X, 0), 0.0)
    den = np.sqrt((R**2) @ M.T); corr = (R @ R.T)/np.maximum(den*den.T, 1e-9)
    return agree, kappa, corr

def vote_nets(X, z):
    a, k, c = vote_sims(X)
    ideal = -np.abs(z[:, None]-z[None, :])
    return {'agree, all ties (current)': np.clip(a, 0, None), 'agree, 10 nearest': knn(a),
            'agree, above median': centred(a), 'kappa (chance-corrected)': np.nan_to_num(k),
            'correlation net of resolution mean': c, 'correlation, 10 nearest': knn(c),
            'ideal points, 10 nearest': knn(ideal)}

def trade_nets(F):
    """F[i,j] = exports i->j."""
    rel = F/np.maximum(F.sum(1, keepdims=True), 1e-9); W = (rel+rel.T)/2
    X = F+F.T; s = X.sum(1); r = X*s.sum()/np.maximum(np.outer(s, s), 1e-9)
    return {'reliance, all ties (current)': W, 'reliance, 10 nearest': knn(W),
            'trade intensity, size removed': (r-1)/(r+1)}

def partitions_louvain(W, g, runs, seed):
    B = modmat(W, g); rng = np.random.default_rng(seed); out = []
    for _ in range(runs):
        p = louvain(B, rng); ind = np.eye(p.max()+1)[p]
        out.append((float((B*(ind @ ind.T)).sum()), p))
    best = max(out, key=lambda t: t[0])[1]
    return best, [p for _, p in out]

def partitions(W, g, runs, seed):
    """Leiden (Traag et al. 2019), modularity with resolution g, each run repeated until it is stable (at most 50 times); best of `runs`.
    Networks with negative weights use signed modularity (positive minus negative layer), as modmat does."""
    import igraph as ig, leidenalg as la
    W = W.copy(); np.fill_diagonal(W, 0); iu = np.triu_indices(len(W), 1); w = W[iu]; L = []
    for s in (1, -1):
        k = s*w > 0
        if k.any(): L.append((s, ig.Graph(n=len(W), edges=list(zip(iu[0][k].tolist(), iu[1][k].tolist())), edge_attrs={'w': np.abs(w[k]).tolist()})))
    B = modmat(W, g); out = []
    for r in range(runs):
        ps = [la.RBConfigurationVertexPartition(G, weights='w', resolution_parameter=g) for _, G in L]
        o = la.Optimiser(); o.set_rng_seed(1000*seed + r)
        for _ in range(50):          # repeat until nothing improves; the cap only matters for signed networks, which can cycle
            d = o.optimise_partition(ps[0], n_iterations=1) if len(ps) == 1 else o.optimise_partition_multiplex(ps, layer_weights=[s for s, _ in L], n_iterations=1)
            if d <= 1e-10: break
        p = np.unique(ps[0].membership, return_inverse=True)[1]; ind = np.eye(p.max()+1)[p]
        out.append((float((B*(ind @ ind.T)).sum()), p))
    return max(out, key=lambda t: t[0])[1], [p for _, p in out]

def one_year(y):
    v = V[V.year == y]
    Xdf = v.assign(x=v.ms_vote.map({'Y': 1, 'A': .5, 'N': 0})).pivot_table(index='ms_code', columns='undl_id', values='x')
    Xdf = Xdf[Xdf.notna().mean(axis=1) >= .5]
    t = T[T.year == y]; z = I[I.year == y].dropna().drop_duplicates('iso3c').set_index('iso3c').IdealPointFP
    C = sorted(set(Xdf.index) & set(t.e) & set(t.m) & set(z.index))
    X = Xdf.loc[C].to_numpy(); zz = z.loc[C].to_numpy()
    F = t.pivot_table(index='e', columns='m', values='v', aggfunc='sum').reindex(index=C, columns=C).fillna(0).to_numpy(copy=True)
    np.fill_diagonal(F, 0)
    rng = np.random.default_rng(y); order = rng.permutation(X.shape[1])
    halves = [vote_nets(X[:, order[h::2]], zz) for h in (0, 1)]
    nets = {**{('vote', k): w for k, w in vote_nets(X, zz).items()}, **{('trade', k): w for k, w in trade_nets(F).items()}}
    rows, parts = [], {}
    for (side, name), W in nets.items():
        for g in GAMMAS:
            best, all_ = partitions(W, g, SEEDS, y)
            sizes = np.bincount(best)
            stab = np.mean([AMI(all_[i], all_[j]) for i in range(len(all_)) for j in range(i+1, len(all_))])
            split = np.nan
            if side == 'vote' and not name.startswith('ideal'):
                split = AMI(partitions(halves[0][name], g, 3, 1)[0], partitions(halves[1][name], g, 3, 2)[0])
            rows.append(dict(year=y, side=side, net=name, gamma=g, groups=int((sizes >= 3).sum()),
                             alone=float((sizes == 1).sum()/len(C)), seed_stab=stab, split_half=split, n=len(C), rollcalls=X.shape[1]))
            parts[(side, name, g)] = pd.Series(best, index=C)
    return rows, y, parts

def ami_on(a, b, f=AMI):
    i = a.index.intersection(b.index); return f(a[i], b[i])

if __name__ == '__main__':
    res = Pool(2).map(one_year, YEARS)
    R = pd.DataFrame([r for rows, _, _ in res for r in rows]); P = {y: p for _, y, p in res}
    R['next_year'] = [ami_on(P[r.year][(r.side, r.net, r.gamma)], P[r.year+1][(r.side, r.net, r.gamma)]) if r.year+1 in P else np.nan for r in R.itertuples()]
    R.to_csv('/tmp/exp/grid_by_year.csv', index=False)
    # --- choose on 2002-2011 only, one network at a time
    S = R[R.year <= 2010].groupby(['side', 'net', 'gamma'])[['groups', 'alone', 'seed_stab', 'split_half', 'next_year']].mean().reset_index()
    S['repro'] = S.split_half.fillna(S.next_year)
    S.to_csv('/tmp/exp/selection_2002_2011.csv', index=False)
    ok = S[(S.seed_stab >= .8) & (S.alone <= .10) & (S.repro >= .6)]
    pick = ok.sort_values(['groups', 'repro'], ascending=False).groupby(['side', 'net']).head(1)
    print('PICKED on 2002-2011'); print(pick.round(2).to_string(index=False))
    missing = set(zip(S.side, S.net)) - set(zip(pick.side, pick.net)); print('no admissible gamma:', missing)
    # --- evaluate on 2012-2024
    out = []
    for v in pick[pick.side == 'vote'].itertuples():
        for t in pick[pick.side == 'trade'].itertuples():
            a = [(P[y][('trade', t.net, t.gamma)], P[y][('vote', v.net, v.gamma)]) for y in range(2012, 2025)]
            out.append(dict(vote=v.net, trade=t.net, g_v=v.gamma, g_t=t.gamma, AMI=np.mean([ami_on(x, y) for x, y in a]),
                            NMI=np.mean([ami_on(x, y, NMI) for x, y in a])))
    print('CROSS-NETWORK 2012-2024 (held out)'); print(pd.DataFrame(out).sort_values('AMI', ascending=False).round(3).to_string(index=False))
