#!/usr/bin/env bash
# 卒論本番: 確認実験の終了を待ち、analysis/convergence_check.py で総ステップ数 T を決めて、
# final_dt_{no_altruism,all_altruists,mixed_altruists}_10.yaml を順に実行する（評価区間は最後の 10 万ステップ）。
#   scripts/run_final_dt.sh [確認実験のプロセスグループ ID]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
WAIT_PGID=${1:-}
if [ -n "$WAIT_PGID" ]; then
  echo "waiting for pilot (pgid $WAIT_PGID) $(date -Is)"
  while pgrep -g "$WAIT_PGID" > /dev/null; do sleep 60; done
fi
grep -q "^done" results/logs/conv_pilot.log || { echo "pilot did not finish normally; abort"; exit 1; }
T=$(cd analysis && PYTHONPATH=../src "../$PY" convergence_check.py | tail -1)
case "$T" in 300000|500000|1000000) ;; *) echo "bad T: $T; abort"; exit 1;; esac
EVAL=$((T - 99999))
echo "decision: total_steps=$T eval_start_step=$EVAL $(date -Is)"
cat analysis/figures/convergence/decision.txt
for model in no_altruism all_altruists mixed_altruists; do
  echo "=== final_dt_${model}_10 $(date -Is) ==="
  "$PY" scripts/run.py "configs/experiments/thesis/final_dt_${model}_10.yaml" \
    --set "simulation.total_steps=$T" --set "simulation.eval_start_step=$EVAL"
done
echo "done $(date -Is)"
