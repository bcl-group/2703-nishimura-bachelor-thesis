#!/usr/bin/env bash
# 卒論解析 1: no_altruism / all_altruists / mixed_altruists の死亡閾値スイープ（configs/experiments/thesis/dt_*.yaml）を順に実行する。
# 引数はそのまま scripts/run.py に渡す。例: scripts/run_thesis_dt.sh --dry-run
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
for model in no_altruism all_altruists mixed_altruists; do
  for board in 10 20; do
    echo "=== dt_${model}_${board} ===" >&2
    "$PY" scripts/run.py "configs/experiments/thesis/dt_${model}_${board}.yaml" "$@"
  done
done
