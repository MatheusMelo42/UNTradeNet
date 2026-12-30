"""MRQAP by year, double semi-partialling (Dekker et al. 2007), primary sample, lagged political variable, with and without importer size.
Run: python mrqap.py <out folder> <year> <permutations>"""
import sys,numpy as np,pandas as pd
O,y,B=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
T=pd.read_parquet(O+'/panel.parquet'); T=T[(T.year==y)].dropna(subset=['distw_harmonic','contig','comlang_off'])
T=T[~T.e.isin(['SRB','SCG'])&~T.m.isin(['SRB','SCG'])]
if y==2024: T=T[(T.e!='CIV')&(T.m!='CIV')]
T['ld']=np.log(T.distw_harmonic.clip(lower=1)); T['ls']=np.log(T.imp); out=[]
def t_(r,n,k): return r*np.sqrt((n-k-2)/(1-r*r))
for x in ('D1','A1'):
    d=T.dropna(subset=[x]); c=sorted(set(d.e)|set(d.m)); ix={a:i for i,a in enumerate(c)}; N=len(c); I=d.e.map(ix).to_numpy(); J=d.m.map(ix).to_numpy(); Y=d.W.to_numpy(float)
    for nm,zc in (('base',['ld','contig','comlang_off']),('size',['ld','contig','comlang_off','ls'])):
        Q=np.column_stack([np.ones(len(d))]+[d[z].to_numpy(float) for z in zc]); X=d[x].to_numpy(float); k=len(zc)
        res=lambda a,Z:a-Z@np.linalg.solve(Z.T@Z,Z.T@a)
        ex=res(X,Q); ry=res(Y,Q); b=np.corrcoef(ry,ex)[0,1]; slope=(ry@ex)/(ex@ex); t0=abs(t_(b,len(d),k)); E=np.full((N,N),np.nan); E[I,J]=ex; rng=np.random.default_rng(42+y); ge=0
        for _ in range(B):
            p=rng.permutation(N); e=E[p[I],p[J]]; ok=~np.isnan(e); Z=Q[ok]; yy=Y[ok]; e=e[ok]; S=np.linalg.solve(Z.T@Z,Z.T@np.column_stack([yy,e])); R=np.column_stack([yy,e])-Z@S
            r=(R[:,0]@R[:,1])/np.sqrt((R[:,0]@R[:,0])*(R[:,1]@R[:,1])); ge+=abs(t_(r,ok.sum(),k))>=t0
        out.append(dict(year=y,x=x,spec=nm,r=b,slope=slope,p=(1+ge)/(B+1),n=len(d),countries=N,meanW=Y.mean(),sdx=X.std()))
pd.DataFrame(out).to_csv(f'{O}/mrqap_{y}.csv',index=False)
