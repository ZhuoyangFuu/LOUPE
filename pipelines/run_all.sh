#!/usr/bin/env bash
# Every split of the paper, then the evaluation and the tables.
# Takes several days on one GPU; run it detached, e.g.
#   nohup setsid bash pipelines/run_all.sh > runs/run_all.log 2>&1 < /dev/null &
# Imran et al. needs the authors' code: set IMRAN_CODE to its folder to include it.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
SPLITS="R0_f0 R0_f1 R0_f2 R2d R4 S4 S2s H4 H2s SEADc SEADr_f0 SEADr_f1 SEADr_f2"
SPLITS="$SPLITS $(ls splits | grep '^TD_' | sed 's/\.json$//' | tr '\n' ' ')"
for s in $SPLITS; do
  bash pipelines/run_split.sh "$s"
done
if [ -n "${IMRAN_CODE:-}" ]; then
  python scripts/baseline_imran.py --code "$IMRAN_CODE" --convert
fi
python scripts/evaluate.py --out results --analyses mondrian sensitivity
python scripts/tables.py --results results
