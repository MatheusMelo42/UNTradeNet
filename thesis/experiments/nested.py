"""Legacy hierarchical experiment. Run clusters.py first."""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score as AMI

from clusters import load_inputs, partitions, trade_nets, vote_sims

T, V, I = load_inputs(sys.argv[1] if len(sys.argv) > 1 else None)
R=pd.read_csv('/tmp/exp/grid_by_year.csv'); e=R[(R.year>=2012)&(R.side=='vote')].groupby(['net','gamma'])[['groups','alone','seed_stab','split_half','next_year']].mean()
print(e.loc[['agree, above median','correlation net of resolution mean','correlation, 10 nearest','agree, 10 nearest']].query('gamma in [0.5,0.75,1.0,1.25,1.5,2.0]').round(2).to_string())

def nested(X, C, depth=0):
    """Split a voting network, then split each bloc again using only its members' votes."""
    W = vote_sims(X)[2]
    W = np.where(~np.eye(len(C), dtype=bool), W - np.median(W[~np.eye(len(C), dtype=bool)]), 0)
    return partitions(W, 1.0, 10, 1)[0]
def two_level(X):
    top = nested(X, range(len(X))); out = top*100
    for b in np.unique(top):
        ix = np.where(top == b)[0]
        if len(ix) >= 12:
            sub = nested(X[ix], ix)
            out[ix] += sub
    return top, np.unique(out, return_inverse=True)[1]
def run(y):
    v=V[V.year==y]
    Xdf=v.assign(x=v.ms_vote.map({'Y':1,'A':.5,'N':0})).pivot_table(index='ms_code',columns='undl_id',values='x')
    Xdf=Xdf[Xdf.notna().mean(axis=1)>=.5]
    t=T[T.year==y]; C=sorted(set(Xdf.index)&set(t.e)&set(t.m)); X=Xdf.loc[C].to_numpy()
    o=np.random.default_rng(y).permutation(X.shape[1])
    top,fine=two_level(X); a=two_level(X[:,o[0::2]]); b=two_level(X[:,o[1::2]])
    F=t.pivot_table(index='e',columns='m',values='v',aggfunc='sum').reindex(index=C,columns=C).fillna(0).to_numpy(copy=True); np.fill_diagonal(F,0)
    tr=partitions(trade_nets(F)['trade intensity, size removed'],0.5,10,y)[0]
    rng=np.random.default_rng(y); obs=AMI(tr,fine); null=[AMI(rng.permutation(tr),fine) for _ in range(200)]
    return dict(year=y, groups_top=top.max()+1, groups_fine=int((np.bincount(fine)>=3).sum()), alone=(np.bincount(fine)==1).sum(),
                split_top=AMI(a[0],b[0]), split_fine=AMI(a[1],b[1]), ami_trade_top=AMI(tr,top), ami_trade_fine=obs, null95=np.quantile(null,.95)), pd.DataFrame(dict(iso=C,vote=fine,top=top,trade=tr))
res=Pool(2).map(run, range(2012,2025))
D=pd.DataFrame([r for r,_ in res]); print('TWO-LEVEL'); print(D.round(2).to_string(index=False)); print(D.mean().round(3).to_string())
p=res[-1][1]
for side in ('vote','trade'):
    print('2024',side)
    for g,s in p.groupby(side):
        if len(s)>=3: print(' ',len(s), ' '.join(s.iso))
