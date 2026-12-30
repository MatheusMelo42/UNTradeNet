"""Regressions of the thesis: Tables 12, 13 and 18 and Figure 12 (sections 3.4.2 and 3.4.3).
Run from the repository root: python src/regressions/thesis/run_all.py [permutations, default 5000]
Needs data/interim/master_dyad_year.parquet, unga_country_year.parquet, gravity_dyad_static.parquet and AgreementScores.Rdata.
Writes csv files, the three LaTeX tables and event.txt to data/processed/thesis_regressions/."""
import os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.abspath(os.path.join(H,'../../..')); O=os.path.join(R,'data/processed/thesis_regressions'); B=sys.argv[1] if len(sys.argv)>1 else '5000'
os.makedirs(O,exist_ok=True); env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
def run(*a):
    r=subprocess.run([sys.executable,os.path.join(H,a[0]),*a[1:]],env=env,capture_output=True,text=True)
    if r.returncode: raise SystemExit(f"{' '.join(a)} failed:\n{r.stderr[-2000:]}")
    print('done',a[0],*a[2:],flush=True); return r.stdout
print(run('prep.py',R,O))
groups=[('0',''),('1',''),('2',''),('3','D1 zeros'),('3','A1 zeros'),('3','core'),('4','noRUSUKR'),('4','no4'),('4','to2021')]
jobs=[(f,O,k,s) for k,s in groups for f in ('ppml.py','ppml_errors.py')]+[('mrqap.py',O,str(y),B) for y in range(2012,2025)]
events=['base','big','to2023','years long']
with ThreadPoolExecutor(3) as ex:
    e=[ex.submit(run,'event.py',w,R) for w in events]; j=[ex.submit(run,*a) for a in jobs]
    [x.result() for x in j]; open(os.path.join(O,'event.txt'),'w').write(''.join(x.result() for x in e))
run('tables.py',O); print('Tables and csv files are in',O)
