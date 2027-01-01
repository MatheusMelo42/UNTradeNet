#!/usr/bin/env bash
# Earlier exploratory pipeline from data/raw. Rebuilds interim files and reports.
# For the reviewed thesis tables and figures run bash thesis/review/reproduce.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=""
for c in python3.12 python3.11 python3.13 python3.10 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3,10))'; then PY=$c; break; fi
done
[ -n "$PY" ] || { echo "Need Python 3.10 or newer (python.org or: brew install python@3.12)"; exit 1; }

# The environment lives outside Google Drive so it is not synced (and broken) again.
VENV="$HOME/.venvs/untradenet"
[ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q -r requirements.txt

# Keep the old results for comparison.
OLD="_previous_run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OLD"
for d in data/interim data/processed reports; do
  [ -d "$d" ] && mkdir -p "$OLD/$(dirname "$d")" && cp -R "$d" "$OLD/$d"
done

{
  python -c 'import igraph, leidenalg, pyfixest, pyarrow'   # fail early, not silently
  python -m pytest -q || echo "WARNING: some tests failed, see above"
  python -m src.data.run_ingestion --config config/analysis.yaml
  python scripts/run_inference.py --config config/analysis.yaml --robustness full_panel,vote_full,core_unga,ppml_lags
  # The core_unga robustness run overwrites mrqap_coefficients_primary.csv: keep it, then rebuild the primary one.
  cp data/processed/mrqap_coefficients_primary.csv data/processed/mrqap_coefficients_core_unga.csv
  python -m src.regressions.mrqap --config config/analysis.yaml --panel primary
  python src/regressions/thesis/run_all.py   # Tables 12, 13 and 21, plus the estimates for Figure 12
  python scripts/export_gephi.py
  python scripts/export_leiden_resolution_sensitivity.py
  python scripts/export_similarity_sensitivity.py
  python scripts/build_advisor_report.py || echo "WARNING: advisor report not built"
  echo "DONE. Old results are in $OLD"
} 2>&1 | tee rerun_log.txt
