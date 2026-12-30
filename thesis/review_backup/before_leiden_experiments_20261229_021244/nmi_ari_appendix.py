"""Appendix table: NMI and ARI by year, between the two networks and within each one (year t against t-1).
Networks as in chapter 3: ten closest partners, kappa (voting) and trade intensity.
Run from UNTradeNet: python thesis/experiments/nmi_ari_appendix.py [louvain|leiden] [gamma_trade] [gamma_vote] [out.csv]"""
import os, sys, warnings; warnings.filterwarnings('ignore')
here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]; method = args[0] if args else 'louvain'
GT = float(args[1]) if len(args) > 1 else 3.25; GV = float(args[2]) if len(args) > 2 else 2.5
out = args[3] if len(args) > 3 else None
sys.argv = [sys.argv[0], here]
exec(open(os.path.join(here, 'cross.py')).read().split("def one(y)")[0].replace("os.path.dirname(os.path.abspath(__file__))", "here"))
from sklearn.metrics import adjusted_rand_score as ARI

def ami_on(a, b, f=AMI):
    i = a.index.intersection(b.index); return f(a[i], b[i])

def best(W, g, y):
    if method == 'louvain': return partitions(W, g, 5, y)[0]
    import igraph as ig, leidenalg
    i, j = np.nonzero(np.triu(W, 1)); G = ig.Graph(n=len(W), edges=list(zip(i.tolist(), j.tolist())))
    ps = [leidenalg.find_partition(G, leidenalg.RBConfigurationVertexPartition, weights=W[i, j].tolist(),
          resolution_parameter=g, n_iterations=-1, seed=42 + r) for r in range(20)]
    return np.array(max(ps, key=lambda p: p.quality()).membership)

def year(y):
    C, X, zz, vn, tn = nets_for(y)
    return y, pd.Series(best(tn['trade intensity, 10 nearest'], GT, y), index=C), pd.Series(best(vn['kappa, 10 nearest'], GV, y), index=C)

if __name__ == '__main__':
    import multiprocessing as mp
    with mp.get_context('fork').Pool(4) as pool: P = {y: (t, v) for y, t, v in pool.map(year, range(2002, 2025))}
    rows = []
    for y, (t, v) in P.items():
        r = dict(year=y, n=len(t), c_trade=t.nunique(), c_vote=v.nunique())
        for nm, a, b in [('cross', t, v)] + ([('trade', t, P[y-1][0]), ('vote', v, P[y-1][1])] if y-1 in P else []):
            for m, f in (('nmi', NMI), ('ari', ARI), ('ami', AMI)): r[f'{nm}_{m}'] = ami_on(a, b, f)
        rows.append(r)
    R = pd.DataFrame(rows); print(R.round(3).to_string(index=False))
    if out: R.to_csv(out, index=False)
