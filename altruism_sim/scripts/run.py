"""実験を実行する。

例:
  python scripts/run.py configs/experiments/evolving_altruism_death_threshold.yaml
  python scripts/run.py configs/experiments/evolving_altruism_death_threshold.yaml --set simulation.total_steps=2000 --set simulation.num_runs=2
  python scripts/run.py --set model=all_altruists --set experiment_name=quick --dry-run
"""
import argparse
import shlex
import sys

import yaml

from altsim.config import expand_conditions, load_config
from altsim.runner import build_tasks, run_experiment


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", nargs="?", help="実験 YAML（省略時は base.yaml のみ）")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="設定の上書き（何度でも指定可）。例: --set energy.death_threshold=-20")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--out", default=None, help="保存先（既定: results/<experiment_name>/<日時>）")
    p.add_argument("--dry-run", action="store_true", help="最終的な設定と条件の一覧を表示して終了")
    args = p.parse_args(argv)

    cfg = load_config(args.experiment, args.set)
    if args.dry_run:
        print(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        conds = expand_conditions(cfg)
        print(f"# conditions: {len(conds)}, runs/condition: {cfg['simulation']['num_runs']}, "
              f"tasks: {len(build_tasks(cfg))}")
        for cid, params, _ in conds:
            print(f"#  [{cid}] {params}")
        return
    command = " ".join(shlex.quote(a) for a in sys.argv)
    out = run_experiment(cfg, out_dir=args.out, workers=args.workers, command=command)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
