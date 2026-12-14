#!/bin/bash
#SBATCH --job-name=tdcs_analyze
#SBATCH --account=ruogu.fang
#SBATCH --qos=ruogu.fang
#SBATCH --partition=hpg-default,hpg-milan,hpg-turin
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# CPU-only report: tables, paired stats and figures (experiments/scripts/tdcs_report.py) plus the qualitative slice
# panel of one run (slice_panels.py; needs that run's prediction NIfTIs, i.e. test.py without -no_save).
# Needs the analysis extras in envs/tdcs (see requirements.txt): matplotlib, scipy.
# Usage: sbatch slurm/analyze.sbatch <out_dir> <slice_results_dir|-> <tdcs_report.py args...>
#   sbatch slurm/analyze.sbatch experiments/00-baseline-seeds/report Results/p128_ece_legacy \
#       --paper --baseline A --run A=Results/p128_ece_legacy,Results/p128_ece_legacy_s1,Results/p128_ece_legacy_s2 \
#       --run B=Results/p128_ece_eq2,Results/p128_ece_eq2_s1,Results/p128_ece_eq2_s2 \
#       --history A=Models/p128_ece_legacy_s1_history.csv --history B=Models/p128_ece_eq2_s1_history.csv
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=${PY:-$SLURM_SUBMIT_DIR/envs/tdcs/bin/python}
OUT=$1; SLICES=$2; shift 2
$PY experiments/scripts/tdcs_report.py --out "$OUT" --cache cache "$@"
if [ "$SLICES" != "-" ]; then
  $PY experiments/scripts/slice_panels.py --results "$SLICES" --cache cache --out "$OUT"
fi
