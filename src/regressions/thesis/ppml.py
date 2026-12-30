from pyfixest import MapDemeaner
"""PPML gravity estimates for Table gravity_ppml_main and the robustness table. Run: python ppml.py <out folder> <group 0-3>
Primary sample: no Serbia (SCG, SRB), no Cote d'Ivoire in 2024. Standard errors clustered by undirected country pair, and by exporter and importer."""
import sys,warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,pyfixest as pf
O,k=sys.argv[1],int(sys.argv[2]); only=sys.argv[3] if len(sys.argv)>3 else ''; C='ld+contig+comlang_off'; F='ey+my'
def load(f,core=False):
    T=pd.read_parquet(f'{O}/{f}.parquet').dropna(subset=['distw_harmonic','contig','comlang_off'])
    if not core: T=T[~T.e.isin(['SRB','SCG'])&~T.m.isin(['SRB','SCG'])&~(((T.e=='CIV')|(T.m=='CIV'))&(T.year==2024))]
    T['v']/=1e6; T['ld']=np.log(T.distw_harmonic.clip(lower=1)); T['ey']=T.e+T.year.astype(str); T['my']=T.m+T.year.astype(str); T['pair']=T.e+T.m; T['up']=[min(a,b)+max(a,b) for a,b in zip(T.e,T.m)]
    if 'ge' in T: T['lge'],T['lgm']=np.log(T['ge']),np.log(T['gm'])
    return T
P=load('panel'); m=P[P.year>=2012]; G='lge+lgm+'; g=m.dropna(subset=['lge','lgm'])
jobs=[[('gdp',f'v~{G}{C}',g),('gdp D1',f'v~{G}D1+{C}',g.dropna(subset=['D1'])),('fe D1',f'v~D1+{C}|{F}',m),('pair D1',f'v~D1|{F}+pair',m),('pair D1 to2023',f'v~D1|{F}+pair',m[m.year<2024]),('fe D1 to2023',f'v~D1+{C}|{F}',m[m.year<2024])],
 [('fe A1',f'v~A1+{C}|{F}',m),('pair A1',f'v~A1|{F}+pair',m),('pair A1 to2023',f'v~A1|{F}+pair',m[m.year<2024]),('fe A1 to2023',f'v~A1+{C}|{F}',m[m.year<2024]),('fe D2',f'v~D2+{C}|{F}',m),('pair D2',f'v~D2|{F}+pair',m),('fe A2',f'v~A2+{C}|{F}',m),('pair A2',f'v~A2|{F}+pair',m)],
 [(f'{n} {x} long',f'v~{x}'+(f'+{C}|{F}' if n=='fe' else f'|{F}+pair'),P[P.year>=2003]) for n in ('fe','pair') for x in ('D1','A1')],
 'sq',None][k]
if jobs=='sq':
    s=load('square'); c=load('panel',True); c=c[c.year>=2012]
    jobs=[(f'{n} {x} {w}',f'v~{x}'+(f'+{C}|{F}' if n=='fe' else f'|{F}+pair'),d) for w,d in (('zeros',s),('core',c)) for n in ('fe','pair') for x in ('D1','A1')]
if k==4:  # which pairs carry the pair-effects estimate
    d=load('panel'); d=d[d.year>=2012]; out=lambda q,L: q[~q.e.isin(L)&~q.m.isin(L)]
    jobs=[(f'{n} {x} {w}',f'v~{x}'+(f'+{C}|{F}' if n=='fe' else f'|{F}+pair'),q) for n in ('pair','fe') for w,q in (('noRUSUKR',out(d,['RUS','UKR'])),('noRUS',out(d,['RUS'])),('no4',out(d,['RUS','UKR','USA','CHN'])),('to2021',d[d.year<=2021])) for x in ('D1','A1')]
jobs=[j for j in jobs if only in j[0]]; R=[]
for n,f,d in jobs:
    x=[c for c in ('D1','A1','D2','A2') if c in f]; d=d.dropna(subset=x)
    if 'pair ' in n:  # pairs that never trade in the sample carry no information once pair effects are included
        for q in ('pair','ey','my'): d=d[d.groupby(q).v.transform('sum')>0]
    fit=pf.fepois(f,data=d,vcov={'CRV1':'up'},**({'demeaner':MapDemeaner(backend='rust')} if 'zeros' in n else {})); t=fit.tidy(); 
    fit.vcov({'CRV1':'e+m'}); t2=fit.tidy()
    try:  # share of deviance explained: 1 - deviance / deviance of a constant-only model
        y=np.asarray(fit._data['v'],float); q=y[y>0]; d0=2*((q*np.log(q/y.mean())).sum()); r2=1-float(np.sum(fit.deviance))/d0 if len(y)==fit._N else np.nan
    except Exception as ex: print('no r2',ex); r2=np.nan
    for i in t.index: R.append(dict(spec=n,term=i,b=t.loc[i,'Estimate'],se_pair=t.loc[i,'Std. Error'],p_pair=t.loc[i,'Pr(>|t|)'],se_2way=t2.loc[i,'Std. Error'],p_2way=t2.loc[i,'Pr(>|t|)'],n=fit._N,n_in=len(d),r2=r2))
    print(n,flush=True); pd.DataFrame(R).to_csv(f'{O}/ppml_{k}{only.replace(" ","_")}.csv',index=False)
