"""保存した結果の読み込み（notebook から使う）。

    from altsim.results import load_results
    r = load_results("evolving_altruism_death_threshold")  # その実験の最新の結果
    r.summary, r.runs, r.timeseries, r.config, r.meta
    m = load_maps(r, condition_id=0, run_id=0)   # record_maps: true のとき
    m.pop_density[t]    # 記録 t 回目の 9 近傍人口密度（個体数の和 / 9）、[S, S]
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .runner import RESULTS_DIR, maps_path


@dataclass
class Results:
    path: Path
    config: dict
    meta: dict
    runs: pd.DataFrame
    summary: pd.DataFrame
    timeseries: pd.DataFrame | None
    genotypes: pd.DataFrame | None

    @property
    def sweep_keys(self) -> list[str]:
        return list((self.config.get("sweep") or {}).keys())


def find_result_dir(name_or_path: str | Path, which: str = "latest") -> Path:
    p = Path(name_or_path)
    if (p / "runs.csv").exists():
        return p
    exp_dir = RESULTS_DIR / str(name_or_path)
    runs = sorted(d for d in exp_dir.iterdir() if (d / "runs.csv").exists()) if exp_dir.exists() else []
    if not runs:
        raise FileNotFoundError(f"no results for '{name_or_path}' under {RESULTS_DIR}")
    if which == "latest":
        return runs[-1]
    return exp_dir / which


def load_results(name_or_path: str | Path, which: str = "latest") -> Results:
    d = find_result_dir(name_or_path, which)

    def opt(name):
        f = d / name
        return pd.read_csv(f) if f.exists() else None

    runs = pd.read_csv(d / "runs.csv")
    # 後から足した指標を、古い結果でも同じ列名で使えるようにする
    if "food_wasted_share_mean" not in runs and {"food_added_mean", "food_overwritten_mean"} <= set(runs):
        total = runs["food_added_mean"] + runs["food_overwritten_mean"]
        runs["food_wasted_share_mean"] = runs["food_overwritten_mean"] / total.where(total > 0)
    return Results(
        path=d,
        config=yaml.safe_load((d / "config_resolved.yaml").read_text(encoding="utf-8")),
        meta=json.loads((d / "meta.json").read_text()),
        runs=runs,
        summary=pd.read_csv(d / "summary.csv"),
        timeseries=opt("timeseries.csv"),
        genotypes=opt("genotypes.csv"),
    )


def list_results() -> pd.DataFrame:
    rows = []
    for meta_file in sorted(RESULTS_DIR.glob("*/*/meta.json")):
        m = json.loads(meta_file.read_text())
        rows.append({"experiment": meta_file.parent.parent.name, "run": meta_file.parent.name,
                     "model": m.get("model"), "seconds": m.get("seconds"), "git_commit": (m.get("git_commit") or "")[:8]})
    return pd.DataFrame(rows)


@dataclass
class Maps:
    """1 試行分の記録時点のマップ（record_maps: true のとき保存される）。"""

    steps: np.ndarray          # [T]
    pop_sum: np.ndarray        # [T, S, S] 9 近傍（トーラス、自分のマスを含む）の個体数の和
    food_sum: np.ndarray       # [T, S, S] 9 近傍の餌の残り回数の和（ステップ終了時 = 食べた後・新しい餌が湧いた後）
    food_pre_sum: np.ndarray | None  # [T, S, S] 同じステップの開始時（食べる前）の餌。古い結果には無い（None）
    genotypes: pd.DataFrame    # step, genotype（'-0+' の文字列、行順）, code, count
    neighborhood: int = 9

    @property
    def pop_density(self) -> np.ndarray:
        return self.pop_sum / self.neighborhood

    @property
    def food_density(self) -> np.ndarray:
        return self.food_sum / self.neighborhood

    @property
    def food_pre_density(self) -> np.ndarray | None:
        return None if self.food_pre_sum is None else self.food_pre_sum / self.neighborhood


def decode_genotype(code: int, n_weights: int, weight_values=(-1, 0, 1)) -> np.ndarray:
    """World.genotype_codes の逆変換。重みを行順に平らにした配列を返す（reshape(weight_shape) で行列に戻る）。"""
    vals = sorted(weight_values)
    k = len(vals)
    digits = []
    for _ in range(n_weights):
        code, d = divmod(int(code), k)
        digits.append(vals[d])
    return np.array(digits[::-1])


def load_maps(result: Results | str | Path, condition_id: int, run_id: int) -> Maps:
    r = result if isinstance(result, Results) else load_results(result)
    z = np.load(maps_path(r.path, condition_id, run_id))
    steps = z["steps"]
    wv = sorted(r.config["network"]["weight_values"])
    sym = {-1: "-", 0: "0", 1: "+"} if min(wv) < 0 else {}
    # 重みの個数: 移動ビット数 + 譲渡ビット（gene）の行 × 観測数
    n_rows = int(np.log2(len(r.config["movement"]["actions"]))) + (1 if r.config["altruism"]["source"] == "gene" else 0)
    n_weights = n_rows * len(r.config["observations"])
    codes = z["geno_code"]
    geno = pd.DataFrame({
        "step": steps[z["geno_record"]] if len(codes) else np.zeros(0, np.int64),
        "genotype": ["".join(sym.get(v, str(v)) for v in decode_genotype(c, n_weights, wv).tolist()) for c in codes],
        "code": codes,
        "count": z["geno_count"],
    })
    food_pre = z["food_pre_sum"] if "food_pre_sum" in z.files else None
    return Maps(steps=steps, pop_sum=z["pop_sum"], food_sum=z["food_sum"], food_pre_sum=food_pre, genotypes=geno)
