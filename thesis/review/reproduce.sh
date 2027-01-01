#!/usr/bin/env bash
# Rebuild the paper from the checked-in interim files and the external inputs
# described in replication.md. Run from the repository root.
set -eo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
out="${OUT:-data/processed/thesis_review}"
agreement="${AGREEMENT:-data/raw/UN/dataverse_files/AgreementScores.Rdata}"
if [[ ! -f "$agreement" ]]; then
  echo "Set AGREEMENT to AgreementScores.Rdata. See thesis/review/replication.md." >&2
  exit 1
fi

products=()
previous=()
if [[ -n "${BACI:-}" ]]; then
  python -m src.regressions.thesis.hs27 "$BACI" "$out/hs27.parquet"
  products=(--hs27 "$out/hs27.parquet")
else
  echo "BACI was not supplied. Omitting the two chapter 27 comparison rows."
fi
if [[ -n "${BACI_PREVIOUS:-}" ]]; then
  previous=(--previous "$BACI_PREVIOUS")
else
  echo "BACI_PREVIOUS was not supplied. Skipping the historical revision check."
fi

python src/regressions/thesis/run_all.py 49999 --out "$out" --agreement "$agreement" "${products[@]}"
python -m thesis.experiments.nmi_ari_appendix --review-dir "$out" --draws 9999
python -m thesis.experiments.descriptives "$out" "${previous[@]}"
python -m thesis.experiments.sensitivity "$out" --draws 9999
python -m thesis.experiments.paper_tables "$out"
python -m thesis.experiments.figures "$out" "$out/figures"
printf 'Tables and data in %s, vector figures in %s/figures\n' "$out" "$out"
