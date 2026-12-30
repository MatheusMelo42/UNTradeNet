"""Standard errors robust to any shared country (Aronow, Samii, Assenova 2015) for every specification in ppml.py.
Run: python ppml_errors.py <out folder> <group 0-4> <text in the specification name>. Writes out/dyad_<group><text>.csv."""
import sys
O_,k_,only_=sys.argv[1],sys.argv[2],sys.argv[3]
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'ppml.py')).read().split("for n,f,d in jobs:")[0])
from scipy.stats import t as T_
for n,f,d in jobs:
    fe=f.split('|')[1].split('+') if '|' in f else []; xs=f.split('|')[0].split('~')[1].split('+'); d=d.dropna(subset=xs)
    while fe:  # drop groups with one observation or without trade, as pyfixest does
        n0=len(d)
        for q in ['pair']*('pair' in fe)+['ey','my']: d=d[(d.groupby(q).v.transform('size')>1)&(d.groupby(q).v.transform('sum')>0)]
        if len(d)==n0: break
    d=d.reset_index(drop=True); kw={'demeaner':MapDemeaner(backend='rust')} if 'zeros' in n else {}
    fit=pf.fepois(f,data=d,vcov={'CRV1':'up'},**kw); assert fit._N==len(d),(fit._N,len(d))
    t=fit.tidy(); d['mu']=np.asarray(fit.predict(type='response')); d=d[d.mu>0]; R=[]
    for x in xs:
        o=[c for c in xs if c!=x]; g=f'{x}~'+('+'.join(o) or '1')+('|'+'+'.join(fe) if fe else '')
        r=pf.feols(g,data=d,weights='mu',**kw); u=np.asarray(d[x]-np.asarray(r.predict())); s=u*(d.v-d.mu).values; H=np.sum(d.mu.values*u*u)
        S=pd.Series(s); C_=S.groupby(d.e.values).sum().add(S.groupby(d.m.values).sum(),fill_value=0); up=S.groupby(d.up.values).sum(); G=len(C_)
        b=t.loc[x,'Estimate']; se=np.sqrt((C_**2).sum()-(up**2).sum())/H*np.sqrt(G/(G-1))
        R.append(dict(spec=n,term=x,b=b,se_pair_pkg=t.loc[x,'Std. Error'],se_pair=np.sqrt((up**2).sum())/H,se_dyad=se,p_dyad=2*T_.sf(abs(b/se),G-1),G=G,n=len(d)))
    pd.DataFrame(R).to_csv(f"{O}/dyad_{k}{n.replace(' ','_')}.csv",index=False); print(n,flush=True)
