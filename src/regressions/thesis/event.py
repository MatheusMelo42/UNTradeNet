"""Standard errors robust to any shared country for the yearly effects (Figure event). Run: python event.py <base|big|to2023|years long> <repository root>"""
import sys; w=sys.argv[1]
import numpy as np,pandas as pd,pyfixest as pf,warnings; warnings.filterwarnings('ignore')
D=sys.argv[2]+'/data/interim/'; I=pd.read_parquet(D+'unga_country_year.parquet').drop_duplicates(['iso3','year']); Z=I.pivot(index='iso3',columns='year',values='ideal_point_fp')
T=pd.read_parquet(D+'master_dyad_year.parquet',columns=['iso3_exporter','iso3_importer','year','exports_usd']).set_axis(['e','m','year','v'],axis=1); T=T[(T.v>0)&(T.e!=T.m)&(T.year>=2003)]
T=T[~T.e.isin(['SRB','SCG'])&~T.m.isin(['SRB','SCG'])&~(((T.e=='CIV')|(T.m=='CIV'))&(T.year==2024))]
g=pd.read_parquet(D+'gravity_dyad_static.parquet').drop_duplicates(['iso3_o','iso3_d']).rename(columns=dict(iso3_o='e',iso3_d='m'))[['e','m','distw_harmonic','contig','comlang_off']].dropna()
T=T.merge(g,on=['e','m']); T['ld']=np.log(T.distw_harmonic.clip(lower=1))
early='early' in w; b=Z[list(range(2003,2012) if early else range(2012,2018))].mean(axis=1)
T['D0']=np.abs(b.reindex(T.e).to_numpy()-b.reindex(T.m).to_numpy()); T=T[T.D0.notna()]
if 'opecx' in w: T=T[~T.e.isin('RUS IRN VEN SAU ARE KWT QAT IRQ DZA LBY NGA AGO GAB GNQ COG'.split())]
if 'opecboth' in w:
    F='RUS IRN VEN SAU ARE KWT QAT IRQ DZA LBY NGA AGO GAB GNQ COG'.split(); T=T[~T.e.isin(F)&~T.m.isin(F)]
if 'big' in w: T=T[~T.e.isin(['CHN','USA','RUS','UKR'])&~T.m.isin(['CHN','USA','RUS','UKR'])]
if 'fuel' in w:
    F='RUS IRN VEN SAU ARE KWT QAT IRQ OMN DZA LBY NGA AGO NOR KAZ AZE BHR TKM GAB GNQ COG BRN TTO ECU COL'.split(); T=T[~T.e.isin(F)&~T.m.isin(F)]
if 'to2023' in w: T=T[T.year<2024]
if 'long' not in w: T=T[T.year>=2012]
T['v']/=1e6; T['ey']=T.e+T.year.astype(str); T['my']=T.m+T.year.astype(str); T['pair']=T.e+T.m; T['up']=[min(a,b)+max(a,b) for a,b in zip(T.e,T.m)]
ys=sorted(T.year.unique()); 
for y in ys: T[f'B{y}']=T.D0*(T.year==y); T[f'g{y}']=T.ld*(T.year==y)
T['post']=(T.year>=2018).astype(int); T['Bp']=T.D0*T.post; T['t']=T.D0*(T.year-2017); T['tpost']=T.t*T.post
c=('+'+'+'.join(f'g{y}' for y in ys if y!=2017)) if 'dist' in w else ''
from scipy.stats import t as T_
def run(rhs):
    d=T; 
    while True:
        n0=len(d)
        for q in ('pair','ey','my'): d=d[d.groupby(q).v.transform('size')>1]
        if len(d)==n0: break
    d=d.reset_index(drop=True); fit=pf.fepois(f'v~{rhs}|ey+my+pair',data=d,vcov={'CRV1':'up'}); assert fit._N==len(d),(fit._N,len(d)); t=fit.tidy()
    d['mu']=np.asarray(fit.predict(type='response')); xs=rhs.split('+')
    U=np.column_stack([np.asarray(d[x]-np.asarray(pf.feols(f'{x}~1|ey+my+pair',data=d,weights='mu').predict())) for x in xs])
    H=np.linalg.inv((U*d.mu.values[:,None]).T@U); S=pd.DataFrame(U*(d.v-d.mu).values[:,None]); g=lambda k: S.groupby(k).sum()
    C=g(d.e.values).add(g(d.m.values),fill_value=0).values; P=g(d.up.values).values; G=len(C)
    V=H@(C.T@C-P.T@P)@H*G/(G-1); Vp=H@(P.T@P)@H
    for j,x in enumerate(xs):
        b=t.loc[x,'Estimate']; s=V[j,j]**.5; print(w,x,round(b,4),'pair',round(t.loc[x,'Std. Error'],4),round(Vp[j,j]**.5,4),'dyad',round(s,4),'p',round(2*T_.sf(abs(b/s),G-1),4),'ci half',round(T_.ppf(.975,G-1)*s,4),flush=True)
if 'years' in w: run('+'.join(f'B{y}' for y in ys if y!=2017))
else: run('Bp'); run('t+tpost')
