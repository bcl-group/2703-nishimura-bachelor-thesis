"""旧 project/ の実装と新しい実装を同じ条件で多数のシードで動かし、統計的に比較する。

乱数の引き方が違うため 1 試行ごとの一致は期待できない。比べるのは試行間の分布
（評価区間の平均個体数・譲渡した個体の割合・ランダム移動の割合）の平均で、Welch の t 値を表示する。
|t| が 3 を超えるものは、どちらかの実装に差がある疑いがある。

例:
  python scripts/compare_with_old.py --models evolving_altruism mixed_altruists --seeds 24 --steps 30000
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OLD_PROJECT = Path(__file__).resolve().parents[2] / "project"

# 旧クラス名と、旧フィールドに渡す引数（新設定から作る）
OLD_CLASSES = {
    "no_altruism": "field_v1_1.FieldV1_1",
    "all_altruists": "field_v2_1.FieldV2_1",
    "mixed_altruists": "field_mix.FieldMix",
    "evolving_altruism": "field_v4_4.FieldV4_4",
}
# 旧コードは「0/1 の重み × 観測 mod 2」なので、比較では新しい既定（3 値重み + ステップ関数）を上書きする
OLD_NETWORK = ["network.activation=parity", "network.weight_values=[0, 1]"]

# evolving_altruism_predators は旧 v4_2 を作り直した別モデル、evolving_altruism_partner_obs は
# 観測を「相手の譲渡経験」に変えたので旧 v4_3 とは別モデル。どちらも比較対象に含めない


def old_kwargs(model: str, cfg: dict) -> dict:
    kw = dict(
        field_size=cfg["world"]["field_size"], mutation_rate=cfg["reproduction"]["mutation_rate"],
        initial_food_prob=cfg["food"]["initial_prob"], step_food_prob=cfg["food"]["step_prob"],
        food_durability=cfg["food"]["durability"], energy_loss_per_step=cfg["energy"]["loss_per_step"],
        reward_food=cfg["food"]["reward"], clone_threshold=cfg["energy"]["clone_threshold"],
        death_threshold=cfg["energy"]["death_threshold"], life_left=cfg["energy"]["life_left"],
        transfer_amount=cfg["transfer"]["amount"],
    )
    if model == "mixed_altruists":
        k = cfg["altruism"]["initial_altruists"]
        kw["initial_altruists"] = k
        kw["initial_non_altruists"] = cfg["world"]["initial_agents"] - k
    else:
        kw["initial_agents"] = cfg["world"]["initial_agents"]
    return kw


RANDOM_LABEL_ATTR = "random_move_count"   # 旧 v1_1 系のフィールドだけが持つ


def run_old(model: str, cfg: dict, seed: int) -> dict:
    sys.path.insert(0, str(OLD_PROJECT))
    import importlib
    mod_name, cls_name = OLD_CLASSES[model].split(".")
    cls = getattr(importlib.import_module(f"src.fields.{mod_name}"), cls_name)
    random.seed(seed)
    np.random.seed(seed)
    field = cls(**old_kwargs(model, cfg))
    total, start = cfg["simulation"]["total_steps"], cfg["simulation"]["eval_start_step"]
    pops, donors, randoms = [], [], []
    for step in range(1, total + 1):
        n = len(field.agents)
        field.step()
        if step >= start:
            pops.append(len(field.agents))
            if n:
                donors.append(field.altruism_count / n)
                if hasattr(field, RANDOM_LABEL_ATTR):
                    randoms.append(field.random_move_count / n)
        if not field.agents:
            return {"extinct": True}
    return {"extinct": False, "population": np.mean(pops), "donors_per_agent": np.mean(donors),
            "rate_random": np.mean(randoms) if randoms else math.nan}


def run_new(model: str, cfg: dict, seed: int) -> dict:
    from altsim.model import World
    from altsim.rng import make_rng
    world = World(cfg, make_rng((seed, 99991)))
    total, start = cfg["simulation"]["total_steps"], cfg["simulation"]["eval_start_step"]
    pops, donors, randoms = [], [], []
    for step in range(1, total + 1):
        info = world.step()
        if step >= start:
            pops.append(world.population)
            if info.n_acting:
                donors.append(info.gave.sum() / info.n_acting)
                randoms.append(info.labels.count("random") / info.n_acting)
        if world.population == 0:
            return {"extinct": True}
    return {"extinct": False, "population": np.mean(pops), "donors_per_agent": np.mean(donors),
            "rate_random": np.mean(randoms)}


def _job(args):
    which, model, cfg, seed = args
    return which, model, cfg["energy"]["death_threshold"], (run_old if which == "old" else run_new)(model, cfg, seed)


def welch_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return math.nan
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return (a.mean() - b.mean()) / se if se > 0 else (0.0 if a.mean() == b.mean() else math.inf)


def main(argv=None):
    from altsim.config import load_config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=list(OLD_CLASSES))
    p.add_argument("--death-thresholds", nargs="+", type=float, default=[-20.0, -5.0])
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--workers", type=int, default=15)
    args = p.parse_args(argv)

    jobs = []
    for model in args.models:
        for dt in args.death_thresholds:
            exp = f"configs/experiments/{model}_death_threshold.yaml"
            cfg = load_config(Path(__file__).resolve().parents[1] / exp, [
                f"simulation.total_steps={args.steps}",
                f"simulation.eval_start_step={args.steps // 2 + 1}",
                f"energy.death_threshold={dt}", "sweep={}", *OLD_NETWORK,
            ])
            for s in range(args.seeds):
                jobs.append(("old", model, cfg, 1000 + s))
                jobs.append(("new", model, cfg, 1000 + s))

    results: dict = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for which, model, dt, res in ex.map(_job, jobs):
            results.setdefault((model, dt), {"old": [], "new": []})[which].append(res)

    metrics = ["population", "donors_per_agent", "rate_random"]
    print(f"{'model':6} {'death':>6} {'extinct old/new':>15}  " +
          "  ".join(f"{m:>30}" for m in metrics))
    print(f"{'':6} {'':>6} {'':>15}  " + "  ".join(f"{'old':>9} {'new':>9} {'t':>9}" for _ in metrics))
    flagged = []
    for (model, dt), r in results.items():
        old = [x for x in r["old"] if not x["extinct"]]
        new = [x for x in r["new"] if not x["extinct"]]
        cells = []
        for m in metrics:
            a = [x[m] for x in old if not math.isnan(x[m])]
            b = [x[m] for x in new if not math.isnan(x[m])]
            t = welch_t(a, b)
            if abs(t) > 3:
                flagged.append((model, dt, m, t))
            fa = f"{np.mean(a):9.4f}" if a else f"{'-':>9}"
            fb = f"{np.mean(b):9.4f}" if b else f"{'-':>9}"
            cells.append(f"{fa} {fb} {t:9.2f}")
        ext = f"{len(r['old']) - len(old)}/{len(r['new']) - len(new)}"
        print(f"{model:6} {dt:6.1f} {ext:>15}  " + "  ".join(cells))
    print()
    if flagged:
        print("|t| > 3 （差がある疑い）:")
        for f in flagged:
            print("  ", f)
    else:
        print("全ての指標で |t| <= 3")


if __name__ == "__main__":
    main()
