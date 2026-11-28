#!/usr/bin/env bash
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mode="${1:-fresh}"
if [[ "$mode" != fresh && "$mode" != resume ]]; then
  echo "Usage: bash run_full_rerun.sh [fresh|resume]" >&2; exit 2
fi
if [[ "$mode" == fresh ]] && [[ -d results ]] && [[ -n "$(find results -type f -print -quit)" ]]; then
  echo "Existing results detected. Extract a new copy for a clean run, or explicitly use resume." >&2; exit 2
fi
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONPATH="$PWD/src"
export MPLCONFIGDIR="$PWD/.mpl-cache"
unset MAKEFLAGS
mkdir -p logs
run_id="$(date -u +%Y%m%dT%H%M%SZ)_$$"
exec > >(tee "logs/${run_id}.log") 2>&1
on_failure() {
  code=$?
  trap - ERR
  printf '%s\n' "FAILED exit=$code; see logs/${run_id}.log" >&2
  printf '%s\n' "failed exit=$code" > "logs/${run_id}_status.txt"
  exit "$code"
}
trap on_failure ERR
printf '%s\n' started > "logs/${run_id}_status.txt"
python scripts/record_rerun.py --run-id "$run_id" --status started
if command -v conda >/dev/null 2>&1 && [[ -n "${CONDA_PREFIX:-}" ]]; then
  conda list --explicit > "logs/${run_id}_conda_explicit.txt"
  conda env export > "logs/${run_id}_environment_resolved.yml"
fi
python -m pip freeze > "logs/${run_id}_pip_freeze.txt"
Rscript -e 'print(sessionInfo())' > "logs/${run_id}_R_before.txt"
make -j1 full-pipeline PYTHON=python ATLAS_TIER=frozen ATLAS_SUBTYPE_COLUMN=subtype
python review/recompute.py
python scripts/report_review_endpoints.py
make -j1 unit-tests validate-strict PYTHON=python
Rscript -e 'library(edgeR); library(limma); print(sessionInfo())' > "logs/${run_id}_R_after.txt"
Rscript -e 'write.csv(as.data.frame(installed.packages()[,c("Package","Version","Built")]), stdout(), row.names=FALSE)' > "logs/${run_id}_R_packages.csv"
python -m pip freeze > "logs/${run_id}_pip_freeze_after.txt"
python scripts/record_rerun.py --run-id "$run_id" --status completed
printf '%s\n' completed > "logs/${run_id}_status.txt"
printf '%s\n' "Completed full pipeline and manuscript age sensitivities. Inspect validation reports and logs."
