"""Build the regression panel. Lags come from the voting data, not from the trade panel. Run: python prep.py <repository root> <out folder>"""
import sys,numpy as np,pandas as pd,pyreadr
R,O=sys.argv[1:3]; D=R+'/data/interim'
M=pd.read_parquet(D+'/master_dyad_year.parquet'); M=M.rename(columns=dict(iso3_exporter='e',iso3_importer='m',exports_usd='v',gdp_usd_exporter='ge',gdp_usd_importer='gm'))
U=pd.read_parquet(D+'/unga_country_year.parquet').drop_duplicates(['iso3','year'])
a=list(pyreadr.read_r(R+'/data/raw/UN/dataverse_files/AgreementScores.Rdata').values())[0]; print(a.columns.tolist(),a.shape)
a=a[a.year.between(2000,2024)][['ccode1','ccode2','year','agree']].dropna()
c=U[['iso3','ccode','year']].copy()
x=a.astype(dict(ccode1=float,ccode2=float,year=int)); c['ccode']=c.ccode.astype(float)
x=x.merge(c.rename(columns=dict(ccode='ccode1',iso3='e')),on=['ccode1','year']).merge(c.rename(columns=dict(ccode='ccode2',iso3='m')),on=['ccode2','year'])
x=pd.concat([x[['e','m','year','agree']],x.rename(columns=dict(e='m',m='e'))[['e','m','year','agree']]]).drop_duplicates(['e','m','year']); x=x[x.e!=x.m]
Z=U.set_index(['iso3','year']).ideal_point_fp
g=M.groupby(['e','m'])[['distw_harmonic','contig','comlang_off']].last().reset_index()
def features(T):
    for l in (0,1,2):
        q=x.assign(year=x.year+l).rename(columns=dict(agree=f'A{l}')); T=T.merge(q,on=['e','m','year'],how='left')
        z=lambda s:Z.reindex(pd.MultiIndex.from_arrays([T[s],T.year-l])).to_numpy()
        T[f'D{l}']=np.abs(z('e')-z('m'))
    return T
T=M[(M.v>0)&(M.e!=M.m)][['e','m','year','v','distw_harmonic','contig','comlang_off','ge','gm','agree_fp']]
T['W']=T.v/T.groupby(['e','year']).v.transform('sum'); T['imp']=T.groupby(['m','year']).v.transform('sum'); T=features(T)
print('A0 against pipeline agree_fp: max diff',(T.A0-T.agree_fp).abs().max(),'NaN mismatch',(T.A0.isna()!=T.agree_fp.isna()).sum())
T.drop(columns='agree_fp').to_parquet(O+'/panel.parquet')
# all ordered pairs of voting countries that appear in trade in that year, zeros filled
S=[]
for y in range(2012,2025):
    t=T[T.year==y]; k=sorted((set(t.e)|set(t.m))&set(U[U.year==y-1].iso3)); S.append(pd.MultiIndex.from_product([k,k,[y]],names=['e','m','year']).to_frame(index=False))
S=pd.concat(S); S=S[S.e!=S.m].merge(T[['e','m','year','v']],on=['e','m','year'],how='left').fillna({'v':0})
gr=pd.read_parquet(D+'/gravity_dyad_static.parquet').rename(columns=dict(iso3_o='e',iso3_d='m')).drop_duplicates(['e','m'])[['e','m','distw_harmonic','contig','comlang_off']]
S=features(S.merge(gr,on=['e','m'],how='left')); S.to_parquet(O+'/square.parquet'); print(len(T),len(S),(S.v==0).mean())
