"""Rebuild the reviewed regression tables and the estimates for Figure 12.

From the repository root, use
python src/regressions/thesis/run_all.py --agreement /path/to/AgreementScores.Rdata
Add --hs27 /path/to/split.parquet for the BACI product check.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "data/processed/thesis_review"


def run(module, *args):
    command = [sys.executable, "-m", f"src.regressions.thesis.{module}", *map(str, args)]
    limits = dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  RAYON_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    subprocess.run(command, check=True, cwd=ROOT, env={**os.environ, **limits})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("permutations", nargs="?", type=int, default=49999,
                        help="Draws per annual test (49,999 in the review)")
    parser.add_argument("--agreement", type=Path)
    parser.add_argument("--hs27", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.permutations < 1 or args.workers < 1:
        parser.error("Both permutations and workers must be positive")
    folder = args.out.resolve()
    if folder == ROOT / "data/processed/thesis_regressions":
        parser.error("Choose a separate output folder to keep the original estimates intact")
    source = ["--agreement", args.agreement.resolve()] if args.agreement else []
    split = ["--hs27", args.hs27.resolve()] if args.hs27 else []
    run("prep", ROOT, folder, *source)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run, "ppml", folder),
                pool.submit(run, "event", folder / "event.csv", *split)]
        jobs.extend(pool.submit(run, "mrqap", folder, year, args.permutations)
                    for year in range(2012, 2025))
        for job in jobs:
            job.result()
    run("tables", folder)
    print(f"Regression results and LaTeX tables written to {folder}")


if __name__ == "__main__":
    main()
