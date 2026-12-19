"""1 試行の集計。全ての実験で同じ指標・同じ列名を出す。

評価区間（eval_start_step 以降）の指標（runs.csv の 1 行）:
  population_mean/std         各ステップの個体数の平均・標準偏差
  altruism_rate_mean/std      各ステップの「譲渡した個体数 / 近傍に他個体が居た個体数」の平均
                              （近傍に誰も居ないステップは除外）
  intent_rate_mean/std        各ステップの「譲渡の意思があった個体数 / 近傍に他個体が居た個体数」の平均
                              意思 = trait: 形質 1 / gene: 譲渡ビット 1。condition や譲渡量（0 でも）に関係しない
  donors_per_agent_mean       各ステップの「譲渡した個体数 / 行動した個体数」の平均
  eat_rate_mean               各ステップの「餌を食べた個体数 / 行動した個体数」の平均（餌との遭遇率）
                              注意: 平衡では 食べた餌の総量 ≈ 餌の供給量 なので、eat_rate はほぼ 供給量/個体数 になり、
                              採餌の上手さではなく個体数の逆数を表す。採餌の比較には food_eaten / food_added を使う
  neighbor_rate_mean          各ステップの「周囲 3x3 に他個体が居た個体数 / 行動した個体数」の平均（群れの度合い）
  エネルギー収支（1 ステップあたりの平均。集団全体）:
    food_eaten_mean           食べた餌のエネルギー
    food_added_mean           発生で実際に増えた餌の量（food_overwritten_mean は上書きで無駄になった量）
    food_wasted_share_mean    【採餌の指標】 food_overwritten の合計 / (food_added + food_overwritten) の合計。
                              発生した餌（発生セル数 × 耐久値）のうち、食べられる前に次の餌で上書きされて無駄になった割合
    food_eaten_share_mean     （使わない）food_eaten の合計 / food_added の合計。食べ残しはいずれ上書きされて food_added から
                              外れるので、定義上ほぼ 1 になり採餌の比較には使えない。古い結果との互換のために残す
    births_mean               出生数
    clone_energy_lost_mean    分裂（reset）で捨てられたエネルギー
    death_energy_removed_mean 死亡とともに消えた負のエネルギーの絶対値（集団全体の E を増やす）
    平衡では 個体数 × loss_per_step ≈ food_eaten − clone_energy_lost + death_energy_removed（− 捕食者の攻撃）
  rate_<action>_mean          各ステップの「その行動をした個体の割合」の平均
  transfer_given_mean         1 ステップあたりに譲渡されたエネルギーの合計（エネルギー収支の列と同じ扱い）
  飢餓エピソード（評価区間に終わったエピソードの数。model.py の説明を参照。全滅した試行でも全滅までの数を出す）:
    starv_eps                 終わったエピソードの数（= starv_died + starv_recovered）
    starv_died / starv_recovered  死亡で終わった数 / 回復で終わった数
    starv_rescued             回復で終わったうち、譲渡がなければ死んでいた数（救済）
    starv_recv_any            受け取った譲渡が 0 より大きかったエピソードの数
    starv_recv_energy         エピソード中に受け取った譲渡の合計
    starv_died_recv_any       死亡で終わったうち、譲渡を受け取っていた数
    starv_birth_eps / starv_birth_died  birth（0 で生まれた時点で飢餓）で始まったエピソードの数 / そのうち死亡した数
    （fall で始まったものは starv_eps − starv_birth_eps）
    死亡はすべて飢餓を通るので、starv_died は評価区間の死亡数 deaths と一致する
    エピソードは譲渡で細切れになるので、救済は次の一生単位の数で見る:
    starv_life_cloned         分裂で終わった一生の数（= 評価区間の出生数の合計）
    starv_life_rescued        そのうち、譲渡がなければ途中で死んでいた数（救済された一生）
    starv_life_recv_energy    終わった一生（死亡・分裂）で受け取った譲渡の合計
  death_age_mean/std, deaths  死亡した個体の年齢
  （trait のとき）alt_ / non_ で始まる同じ指標を利他集団・非利他集団に分けて出す

時系列（timeseries.csv、step 1 と record_every ごと）:
  区間の指標（直前の記録から今回までの集計）: altruism_rate, intent_rate, eat_rate, neighbor_rate, rate_<action>,
    エネルギー収支（1 ステップあたり）food_eaten, food_added, food_overwritten, births, clone_energy_lost, death_energy_removed
  記録時点の値: population, mean_energy, 重みの周辺頻度 w_<出力>_<観測>_<m1|z|p1>
  （出力は move0, move1, ..., give。値 -1/0/1 をそれぞれ m1/z/p1 と書く）
record_maps: true のときは記録時点の 9 近傍密度マップと遺伝子型頻度も保持する（runner が npz に保存）。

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


def neighborhood_sum(grid: np.ndarray) -> np.ndarray:
    """各マスについて、そのマスを含む 3x3 近傍（トーラス）の値の和。盤面が 3 未満でも重複して数えない。"""
    size = grid.shape[0]
    shifts = sorted({d % size for d in (-1, 0, 1)})
    out = np.zeros_like(grid, dtype=np.int64)
    for dx in shifts:
        for dy in shifts:
            out += np.roll(grid, (dx, dy), axis=(0, 1))
    return out


def wasted_share(food_added: float, food_overwritten: float) -> float:
    """発生した餌のうち、食べられる前に上書きされて無駄になった割合（平均どうしの比 = 合計どうしの比）。"""
    total = food_added + food_overwritten
    return food_overwritten / total if total and not math.isnan(total) else math.nan


BUDGET = ["food_eaten", "food_added", "food_overwritten", "births", "clone_energy_lost", "death_energy_removed",
          "transfer_given"]
STARV = ["eps", "died", "recovered", "rescued", "recv_any", "recv_energy", "died_recv_any", "birth_eps", "birth_died",
         "life_cloned", "life_rescued", "life_recv_energy"]


class Recorder:
    def __init__(self, cfg: dict, *, record_timeseries: bool):
        sim = cfg["simulation"]
        self.eval_start = int(sim["eval_start_step"])
        self.record_every = int(sim["record_every"]) if record_timeseries else 0
        self.record_genotypes = bool(sim["record_genotypes"]) and self.record_every > 0
        self.record_maps = bool(sim["record_maps"]) and self.record_every > 0
        self.maps: dict[str, list] = {"steps": [], "pop_sum": [], "food_sum": [], "food_pre_sum": [],
                                      "geno_record": [], "geno_code": [], "geno_count": []}
        self._weight_cols: list[tuple[str, tuple, int]] | None = None
        self.labels = action_labels(cfg)
        self.groups = {"": None}
        if cfg["altruism"]["source"] == "trait":
            self.groups = {"": None, "alt_": 1, "non_": 0}
        self.acc: dict[str, Accum] = defaultdict(Accum)
        self.timeseries: list[dict] = []
        self.genotypes: list[dict] = []
        self._interval = defaultdict(float)
        self.starv: dict[str, float] = defaultdict(float)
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
            intents = int((info.intent & m).sum())
            eaters = int(((info.food_gain > 0) & m).sum())
            labels = [lab for lab, keep in zip(info.labels, m) if keep]
            pop = world.population if group is None else int((world.level == group).sum())
            dead = info.death_ages if group is None else info.death_ages[info.death_groups == group]

            if in_eval:
                self.acc[f"{prefix}population"].add(pop)
                if neighbors > 0:
                    self.acc[f"{prefix}altruism_rate"].add(donors / neighbors)
                    self.acc[f"{prefix}intent_rate"].add(intents / neighbors)
                if acting > 0:
                    self.acc[f"{prefix}donors_per_agent"].add(donors / acting)
                    self.acc[f"{prefix}eat_rate"].add(eaters / acting)
                    self.acc[f"{prefix}neighbor_rate"].add(neighbors / acting)
                    for lab in self.labels:
                        self.acc[f"{prefix}rate_{lab}"].add(labels.count(lab) / acting)
                for a in dead.tolist():
                    self.acc[f"{prefix}death_age"].add(a)

            if in_eval and info.starv_died is not None:
                self._count_starvation(prefix, info, m)

            if self.record_every:
                iv = self._interval
                iv[f"{prefix}neighbors"] += neighbors
                iv[f"{prefix}donors"] += donors
                iv[f"{prefix}intents"] += intents
                iv[f"{prefix}eaters"] += eaters
                iv[f"{prefix}acting"] += acting
                for lab in self.labels:
                    iv[f"{prefix}{lab}"] += labels.count(lab)

        budget = {
            "food_eaten": float(info.food_gain.sum()), "food_added": info.food_added,
            "food_overwritten": info.food_overwritten, "births": int(info.cloned.sum()),
            "clone_energy_lost": info.clone_energy_lost, "death_energy_removed": info.death_energy_removed,
            "transfer_given": float(info.given.sum()),
        }
        if in_eval:
            for k, v in budget.items():
                self.acc[k].add(v)
        if self.record_every:
            for k, v in budget.items():
                self._interval[f"b_{k}"] += v
            self._interval["b_steps"] += 1

        if self.record_every and (step == 1 or step % self.record_every == 0 or world.population == 0):
            self._record_sample(step, world, info)

        if world.population == 0 and self.extinct_step is None:
            self.extinct_step = step

    def _count_starvation(self, prefix: str, info: StepInfo, m: np.ndarray) -> None:
        died = info.starv_died & m
        rec = info.starv_recovered & m
        ended = died | rec
        recv_any = ended & (info.starv_recv > 0)
        c = self.starv
        c[f"{prefix}eps"] += int(ended.sum())
        c[f"{prefix}died"] += int(died.sum())
        c[f"{prefix}recovered"] += int(rec.sum())
        c[f"{prefix}rescued"] += int((info.starv_rescued & m).sum())
        c[f"{prefix}recv_any"] += int(recv_any.sum())
        c[f"{prefix}recv_energy"] += float(info.starv_recv[ended].sum())
        c[f"{prefix}died_recv_any"] += int((recv_any & died).sum())
        c[f"{prefix}birth_eps"] += int((ended & info.starv_birth).sum())
        c[f"{prefix}birth_died"] += int((died & info.starv_birth).sum())
        c[f"{prefix}life_cloned"] += int((info.cloned & m).sum())
        c[f"{prefix}life_rescued"] += int((info.life_rescued & m).sum())
        c[f"{prefix}life_recv_energy"] += float(info.life_recv[m].sum())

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
            row[f"{prefix}intent_rate"] = iv[f"{prefix}intents"] / nb if nb else math.nan
            row[f"{prefix}eat_rate"] = iv[f"{prefix}eaters"] / ac if ac else math.nan
            row[f"{prefix}neighbor_rate"] = nb / ac if ac else math.nan
            for lab in self.labels:
                row[f"{prefix}rate_{lab}"] = iv[f"{prefix}{lab}"] / ac if ac else math.nan
        nsteps = iv["b_steps"]
        for k in BUDGET:
            row[k] = iv[f"b_{k}"] / nsteps if nsteps else math.nan
        row.update(self._weight_freqs(world))
        self.timeseries.append(row)
        if self.record_genotypes:
            for g, c in sorted(world.genotype_counts().items()):
                self.genotypes.append({"step": step, "genotype": g, "count": c})
        if self.record_maps:
            self._record_maps(step, world, info)
        self._interval = defaultdict(float)

    def _weight_freqs(self, world: World) -> dict:
        """重み行列の各要素について、各値を取る個体の割合（記録時点）。"""
        if self._weight_cols is None:
            n_out, n_obs = world.weight_shape
            outs = [f"move{k}" for k in range(world.n_move_bits)]
            if world.source == "gene":
                outs.append("give")
            obs_names = world.cfg["observations"]
            sym = {-1: "m1", 0: "z", 1: "p1"}
            self._weight_cols = [
                (f"w_{outs[o]}_{obs_names[i]}_{sym.get(v, f'v{v}')}", (o, i), v)
                for o in range(n_out) for i in range(n_obs) for v in world.weight_values.tolist()
            ]
        n = world.population
        return {name: (float((world.weights[:, o, i] == v).mean()) if n else math.nan)
                for name, (o, i), v in self._weight_cols}

    def _record_maps(self, step: int, world: World, info: StepInfo) -> None:
        mp = self.maps
        size = world.size
        counts = np.zeros((size, size), dtype=np.int64)
        if world.population:
            np.add.at(counts, (world.pos[:, 0], world.pos[:, 1]), 1)
        mp["steps"].append(step)
        mp["pop_sum"].append(neighborhood_sum(counts))
        mp["food_sum"].append(neighborhood_sum(world.food))              # ステップ終了時（食べた後・湧いた後）
        mp["food_pre_sum"].append(neighborhood_sum(info.food_before))    # 同じステップの開始時（食べる前）
        if world.population:
            codes, cnt = np.unique(world.genotype_codes(), return_counts=True)
            mp["geno_record"].append(np.full(len(codes), len(mp["steps"]) - 1, np.int64))
            mp["geno_code"].append(codes.astype(np.int64))
            mp["geno_count"].append(cnt.astype(np.int64))

    def maps_arrays(self) -> dict[str, np.ndarray] | None:
        """npz に保存する配列。record_maps が false なら None。"""
        if not self.record_maps:
            return None
        mp = self.maps
        cat = (lambda xs: np.concatenate(xs) if xs else np.zeros(0, np.int64))
        return {
            "steps": np.asarray(mp["steps"], np.int64),
            "pop_sum": np.asarray(mp["pop_sum"], np.uint16),
            "food_sum": np.asarray(mp["food_sum"], np.uint16),
            "food_pre_sum": np.asarray(mp["food_pre_sum"], np.uint16),
            "geno_record": cat(mp["geno_record"]),
            "geno_code": cat(mp["geno_code"]),
            "geno_count": cat(mp["geno_count"]),
        }

    def summary(self, world: World) -> dict:
        extinct = world.population == 0
        out = {"is_extinct": extinct, "extinct_step": self.extinct_step,
               "final_population": world.population}
        names = ["population", "altruism_rate", "intent_rate", "donors_per_agent", "eat_rate",
                 "neighbor_rate", "death_age"] + \
                [f"rate_{lab}" for lab in self.labels]
        for prefix in self.groups:
            for name in names:
                key = f"{prefix}{name}"
                mean, std = self.acc[key].result() if key in self.acc else (math.nan, math.nan)
                if extinct:
                    mean, std = math.nan, math.nan
                out[f"{key}_mean"] = mean
                if name in ("population", "altruism_rate", "intent_rate", "death_age"):
                    out[f"{key}_std"] = std
            if not extinct:
                out[f"{prefix}deaths"] = self.acc[f"{prefix}death_age"].n
            for k in STARV:
                out[f"{prefix}starv_{k}"] = self.starv[f"{prefix}{k}"]
        for k in BUDGET:
            out[f"{k}_mean"] = math.nan if extinct or k not in self.acc else self.acc[k].result()[0]
        fa = out["food_added_mean"]
        out["food_eaten_share_mean"] = out["food_eaten_mean"] / fa if fa and not math.isnan(fa) else math.nan
        out["food_wasted_share_mean"] = wasted_share(fa, out["food_overwritten_mean"])
        return out
