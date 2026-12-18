"""グリッド展開・並列実行・保存。

保存先: results/<experiment_name>/<日時>/
  config_resolved.yaml  重ね合わせ後の設定（sweep を含む）。これだけで再実行できる
  meta.json             git commit、実行時間、コマンドなど
  runs.csv              1 行 = 1 条件 × 1 試行
  summary.csv           1 行 = 1 条件（全滅しなかった試行の平均など）
  timeseries.csv        record_every ごとの時系列
  genotypes.csv         （record_genotypes: true のとき）
  maps/c<条件>_r<試行>.npz （record_maps: true のとき）9 近傍の人口・餌の和と遺伝子型の頻度
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import PACKAGE_ROOT, expand_conditions
from .metrics import Recorder
from .model import World
from .rng import make_rng, seed_key

RESULTS_DIR = PACKAGE_ROOT / "results"


def run_single(cfg: dict, condition_id: int = 0, run_id: int = 0, *, record_timeseries: bool = True):
    """1 条件 × 1 試行を実行し (行の辞書, 時系列の行, 遺伝子型の行, マップの配列 or None) を返す。cfg は sweep 展開済み。"""
    key = seed_key(cfg["seed"]["base_seed"], condition_id, run_id, cfg["seed"]["share_across_conditions"])
    rng = make_rng(key)
    world = World(cfg, rng)
    rec = Recorder(cfg, record_timeseries=record_timeseries)
    total = int(cfg["simulation"]["total_steps"])
    for step in range(1, total + 1):
        info = world.step()
        rec.observe(step, info, world)
        if world.population == 0:
            break
    row = {"condition_id": condition_id, "run_id": run_id, "seed": "-".join(map(str, key)),
           "steps_done": world.step_count, **rec.summary(world)}
    return row, rec.timeseries, rec.genotypes, rec.maps_arrays()


def _task(args):
    cfg, condition_id, params, run_id, record_ts = args
    t0 = time.time()
    row, ts, geno, maps = run_single(cfg, condition_id, run_id, record_timeseries=record_ts)
    ident = {"condition_id": condition_id, **params, "run_id": run_id}
    row = {**ident, **{k: v for k, v in row.items() if k not in ident}, "seconds": time.time() - t0}
    ts = [{**ident, **r} for r in ts]
    geno = [{**ident, **r} for r in geno]
    return row, ts, geno, maps


def maps_path(out_dir: str | Path, condition_id: int, run_id: int) -> Path:
    return Path(out_dir) / "maps" / f"c{condition_id}_r{run_id}.npz"


def _save_maps(maps_dir, row, maps) -> None:
    if maps_dir is None or maps is None:
        return
    path = maps_path(maps_dir, row["condition_id"], row["run_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **maps)


def build_tasks(cfg: dict):
    tasks = []
    sim = cfg["simulation"]
    for cond_id, params, resolved in expand_conditions(cfg):
        for run_id in range(int(sim["num_runs"])):
            record = sim["record_every"] > 0 and (sim["record_runs"] == "all" or run_id == 0)
            tasks.append((resolved, cond_id, params, run_id, record))
    return tasks


def run_tasks(tasks, workers: int, progress: bool = True, maps_dir: str | Path | None = None):
    """maps_dir を与えると、マップ（record_maps）を試行ごとに maps_dir/maps/ に保存する。"""
    rows, ts, geno = [], [], []
    t0 = time.time()
    if workers <= 1:
        it = (_task(t) for t in tasks)
        for k, (r, t, g, m) in enumerate(it, 1):
            rows.append(r); ts.extend(t); geno.extend(g)
            _save_maps(maps_dir, r, m)
            if progress:
                _progress(k, len(tasks), t0)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_task, t) for t in tasks]
            for k, fut in enumerate(as_completed(futures), 1):
                r, t, g, m = fut.result()
                rows.append(r); ts.extend(t); geno.extend(g)
                _save_maps(maps_dir, r, m)
                if progress:
                    _progress(k, len(tasks), t0)
    order = ["condition_id", "run_id"]
    runs = pd.DataFrame(rows).sort_values(order).reset_index(drop=True)
    ts_df = pd.DataFrame(ts)
    if len(ts_df):
        ts_df = ts_df.sort_values(order + ["step"]).reset_index(drop=True)
    geno_df = pd.DataFrame(geno)
    if len(geno_df):
        geno_df = geno_df.sort_values(order + ["step", "genotype"]).reset_index(drop=True)
    return runs, ts_df, geno_df


def _progress(done, total, t0):
    elapsed = time.time() - t0
    eta = elapsed / done * (total - done)
    print(f"\r[{done}/{total}] elapsed {elapsed:7.1f}s  eta {eta:7.1f}s", end="", file=sys.stderr, flush=True)
    if done == total:
        print(file=sys.stderr)


def summarize(runs: pd.DataFrame, sweep_keys: list[str]) -> pd.DataFrame:
    """条件ごとに、全滅しなかった試行の平均と試行間の標準偏差をまとめる。"""
    group_cols = ["condition_id", *sweep_keys]
    metric_cols = [c for c in runs.columns if c.endswith("_mean")]
    rows = []
    for keys, g in runs.groupby(group_cols, sort=True, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        row["total_runs"] = len(g)
        row["survived_runs"] = int((~g["is_extinct"].astype(bool)).sum())
        row["survival_rate"] = row["survived_runs"] / len(g)
        alive = g[~g["is_extinct"].astype(bool)]
        for c in metric_cols:
            vals = alive[c].dropna()
            row[c] = vals.mean() if len(vals) else np.nan
            row[c.replace("_mean", "_sd_between_runs")] = vals.std(ddof=1) if len(vals) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def git_commit() -> str | None:
    # リモート実行（scripts/remote/）ではコピー先に .git が無いので、投入時のコミットを環境変数で受け取る
    if os.environ.get("ALTSIM_GIT_COMMIT"):
        return os.environ["ALTSIM_GIT_COMMIT"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PACKAGE_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def git_dirty() -> bool | None:
    if os.environ.get("ALTSIM_GIT_DIRTY") in ("true", "false"):
        return os.environ["ALTSIM_GIT_DIRTY"] == "true"
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=PACKAGE_ROOT,
                             capture_output=True, text=True, check=True).stdout
        return bool(out.strip())
    except Exception:
        return None


def run_experiment(cfg: dict, *, out_dir: str | Path | None = None, workers: int | None = None,
                   progress: bool = True, command: str | None = None) -> Path:
    workers = int(workers if workers is not None else cfg["simulation"]["workers"])
    workers = max(1, min(workers, os.cpu_count() or 1))
    if out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = RESULTS_DIR / cfg["experiment_name"] / stamp
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    with open(out_dir / "config_resolved.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    started = datetime.now()
    meta = {
        "experiment_name": cfg["experiment_name"], "model": cfg.get("model"),
        "started": started.isoformat(timespec="seconds"), "command": command,
        "git_commit": git_commit(), "git_dirty": git_dirty(),
        "python": platform.python_version(), "numpy": np.__version__, "host": platform.node(),
        "workers": workers,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    tasks = build_tasks(cfg)
    runs, ts, geno = run_tasks(tasks, workers, progress, maps_dir=out_dir)
    sweep_keys = list((cfg.get("sweep") or {}).keys())
    runs.to_csv(out_dir / "runs.csv", index=False)
    summarize(runs, sweep_keys).to_csv(out_dir / "summary.csv", index=False)
    if len(ts):
        ts.to_csv(out_dir / "timeseries.csv", index=False)
    if len(geno):
        geno.to_csv(out_dir / "genotypes.csv", index=False)

    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    meta["seconds"] = (datetime.now() - started).total_seconds()
    meta["n_tasks"] = len(tasks)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return out_dir
