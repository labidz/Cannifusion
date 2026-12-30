#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-sample}"
STAGE="${2:-all}"
SHARD="${3:-0/1}"
CFG="configs/${MODE}.yaml"
WORK="$MODE"
if [ "$MODE" = full ]; then WORK=.; fi
PICK=()
if [ "${SELECTED:-0}" = 1 ]; then PICK=(--selected "$WORK/sweeps/selected.yaml"); fi
TABLES="${TABLES:-2 3 4 fig3 5 extra}"
case "$MODE" in sample|public|standin|full) ;; *) echo "usage: run.sh sample|public|standin|full [all|prep|sweep|grid|report] [i/n]"; exit 1 ;; esac
wants() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }
if wants prep; then
  if [ "$MODE" != sample ]; then python code/fetch_public.py --config "$CFG"; fi
  if [ "$MODE" = sample ] || [ "$MODE" = standin ]; then python code/make_standin.py --config "$CFG"; fi
  python code/build_manifests.py --config "$CFG"
fi
if wants sweep && [ "$MODE" != public ]; then python sweeps/sweep.py --config "$CFG" --shard "$SHARD"; fi
if wants grid; then python code/run_grid.py --config "$CFG" --tables $TABLES --shard "$SHARD" "${PICK[@]}"; fi
if wants report; then
  python code/efficiency.py --config "$CFG"
  if [ "$MODE" != public ]; then python code/attention_analysis.py --config "$CFG"; fi
  python code/make_tables.py --config "$CFG"
fi
