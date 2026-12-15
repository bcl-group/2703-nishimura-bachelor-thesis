"""1 試行の集計。全ての実験で同じ指標・同じ列名を出す。

評価区間（eval_start_step 以降）の指標（runs.csv の 1 行）:
  population_mean/std         各ステップの個体数の平均・標準偏差
  altruism_rate_mean/std      各ステップの「譲渡した個体数 / 近傍に他個体が居た個体数」の平均
                              （近傍に誰も居ないステップは除外）
  donors_per_agent_mean       各ステップの「譲渡した個体数 / 行動した個体数」の平均
  rate_<action>_mean          各ステップの「その行動をした個体の割合」の平均
  death_age_mean/std, deaths  死亡した個体の年齢
  （trait のとき）alt_ / non_ で始まる同じ指標を利他集団・非利他集団に分けて出す

全滅したときの扱い: is_extinct=True, extinct_step にそのステップを入れ、
評価区間の指標は NaN にする（0 として扱いたい場合は解析側で final_population=0 を使う）。
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .model import StepInfo, World


class Accum:
    """平均と標準偏差を逐次計算する（Welford 法）。"""

    __slots__ = ("n", "mean", "m2")

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, x: float) -> None:
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    def result(self) -> tuple[float, float]:
        if self.n == 0:
            return math.nan, math.nan
        std = math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else math.nan
        return self.mean, std


def action_labels(cfg: dict) -> list[str]:
    labels = list(dict.fromkeys(cfg["movement"]["actions"]))
    if "random" not in labels:
        labels.append("random")
    return labels


class Recorder:
    def __init__(self, cfg: dict, *, record_timeseries: bool):
        sim = cfg["simulation"]
        self.eval_start = int(sim["eval_start_step"])
        self.record_every = int(sim["record_every"]) if record_timeseries else 0
        self.record_genotypes = bool(sim["record_genotypes"]) and self.record_every > 0
        self.labels = action_labels(cfg)
        self.groups = {"": None}
        if cfg["altruism"]["source"] == "trait":
            self.groups = {"": None, "alt_": 1, "non_": 0}
        self.acc: dict[str, Accum] = defaultdict(Accum)
        self.timeseries: list[dict] = []
        self.genotypes: list[dict] = []
        self._interval = defaultdict(float)
        self.extinct_step: int | None = None

    # 集団 g（None は全体）に属する個体のマスク
    @staticmethod
    def _mask(info: StepInfo, group):
        if group is None:
            return np.ones(info.n_acting, dtype=bool)
        return info.groups == group

    def observe(self, step: int, info: StepInfo, world: World) -> None:
        in_eval = step >= self.eval_start
        for prefix, group in self.groups.items():
            m = self._mask(info, group)
            acting = int(m.sum())
            neighbors = int((info.has_neighbor & m).sum())
            donors = int((info.gave & m).sum())
            labels = [lab for lab, keep in zip(info.labels, m) if keep]
            pop = world.population if group is None else int((world.level == group).sum())
            dead = info.death_ages if group is None else info.death_ages[info.death_groups == group]

            if in_eval:
                self.acc[f"{prefix}population"].add(pop)
                if neighbors > 0:
                    self.acc[f"{prefix}altruism_rate"].add(donors / neighbors)
                if acting > 0:
                    self.acc[f"{prefix}donors_per_agent"].add(donors / acting)
                    for lab in self.labels:
                        self.acc[f"{prefix}rate_{lab}"].add(labels.count(lab) / acting)
                for a in dead.tolist():
                    self.acc[f"{prefix}death_age"].add(a)

            if self.record_every:
                iv = self._interval
                iv[f"{prefix}neighbors"] += neighbors
                iv[f"{prefix}donors"] += donors
                iv[f"{prefix}acting"] += acting
                for lab in self.labels:
                    iv[f"{prefix}{lab}"] += labels.count(lab)

        if self.record_every and (step % self.record_every == 0 or world.population == 0):
            self._record_sample(step, world, info)

        if world.population == 0 and self.extinct_step is None:
            self.extinct_step = step

    def _record_sample(self, step: int, world: World, info: StepInfo) -> None:
        iv = self._interval
        row = {"step": step, "population": world.population,
               "mean_energy": float(world.energy.mean()) if world.population else math.nan}
        if world.predators_enabled:
            row["predators"] = int(world.predators.sum())
        for prefix, group in self.groups.items():
            if group is not None:
                row[f"{prefix}population"] = int((world.level == group).sum())
            nb, ac = iv[f"{prefix}neighbors"], iv[f"{prefix}acting"]
            row[f"{prefix}altruism_rate"] = iv[f"{prefix}donors"] / nb if nb else math.nan
            for lab in self.labels:
                row[f"{prefix}rate_{lab}"] = iv[f"{prefix}{lab}"] / ac if ac else math.nan
        self.timeseries.append(row)
        if self.record_genotypes:
            for g, c in sorted(world.genotype_counts().items()):
                self.genotypes.append({"step": step, "genotype": g, "count": c})
        self._interval = defaultdict(float)

    def summary(self, world: World) -> dict:
        extinct = world.population == 0
        out = {"is_extinct": extinct, "extinct_step": self.extinct_step,
               "final_population": world.population}
        names = ["population", "altruism_rate", "donors_per_agent", "death_age"] + \
                [f"rate_{lab}" for lab in self.labels]
        for prefix in self.groups:
            for name in names:
                key = f"{prefix}{name}"
                mean, std = self.acc[key].result() if key in self.acc else (math.nan, math.nan)
                if extinct:
                    mean, std = math.nan, math.nan
                out[f"{key}_mean"] = mean
                if name in ("population", "altruism_rate", "death_age"):
                    out[f"{key}_std"] = std
            if not extinct:
                out[f"{prefix}deaths"] = self.acc[f"{prefix}death_age"].n
        return out
