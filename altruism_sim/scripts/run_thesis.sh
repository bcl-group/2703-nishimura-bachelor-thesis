#!/usr/bin/env bash
# 卒論本実験（configs/experiments/thesis/ の 10 ファイル）を順に実行する。
# 引数はそのまま scripts/run.py に渡す（全ファイル共通の上書き）。例:
#   scripts/run_thesis.sh --set simulation.total_steps=600000 --set simulation.eval_start_step=300001
#   scripts/run_thesis.sh --dry-run
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
for model in no_altruism all_altruists mixed_altruists evolving_altruism evolving_altruism_partner_obs; do
  for board in 10 20; do
    echo "=== ${model}_${board} ===" >&2
    "$PY" scripts/run.py "configs/experiments/thesis/${model}_${board}.yaml" "$@"
  done
done
