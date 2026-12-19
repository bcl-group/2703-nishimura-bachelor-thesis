"""World: 盤面と個体集団の状態、および 1 ステップの処理。

1 ステップの処理順序はこのファイルの World.step() にだけ書かれている。
バージョンごとの違いは設定と components/ の部品で表す。

処理順序（全個体が「ステップ開始時のスナップショット」を見て同時に行動する）:
  1. スナップショットを取る（位置・エネルギー・餌・捕食者・利他レベル）
  2. 各個体が周囲を観測する（近傍の相手・餌・方向のランダム選択もここ）
  3. 重み × 観測 から出力ビットを決める（全個体まとめて行列計算）
     step: Σ w·x > 0 なら 1 / parity: Σ w·x mod 2（network.activation）
  4. 移動先と譲渡を決める
  5. 全個体が同時に移動する
  6. （捕食者あり）移動後の位置で捕食者が攻撃する
  7. 移動先の餌を取り合う（足りなければ抽選）
  8. エネルギー更新: E = E0 - 消費 - 譲渡 + 受取 + 餌 - 攻撃、年齢 +1
  9. 死亡（E <= death_threshold）→ 分裂（E >= clone_threshold）
 10. 餌を減らす →（捕食者あり）捕食者の消滅・発生 → 餌の発生

飢餓エピソード（集計用。行動には影響しない）:
  個体のエネルギーが「飢餓」（E <= death_threshold + life_left）に入ってから、死亡するか、飢餓を抜ける（回復）までを
  1 回のエピソードとして追う。始まり方は 2 種類:
    fall  : 飢餓でない状態から下がって入った
    birth : エネルギー 0 で生まれた（または分裂で 0 に戻った）時点ですでに飢餓だった（死亡閾値 > -5 のとき）
  エピソード中に受け取った譲渡の量と、「受け取った分を引いたエネルギー」（影のエネルギー）の最小値を記録する。
  回復したエピソードのうち、影のエネルギーが一度でも死亡閾値以下になったもの = 譲渡がなければ死んでいた（救済）。
  （譲渡を受けなかった場合の行動の変化は考えない、単純な見積もり）
  注意: 譲渡で飢餓の境目のすぐ上に出て、すぐまた飢餓に戻ることが多いので、エピソードは細切れになる。
  救済の判定は、一生（生まれてから、または前の分裂から、死亡・分裂まで）で行う life_* のほうを使う:
    life_recv       一生の間に受け取った譲渡の合計
    影のエネルギー  E − life_recv の一生の最小値が死亡閾値以下 = 譲渡がなければその一生のどこかで死んでいた
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .components import altruism as alt
from .components.context import Ctx
from .components.movement import MOVES, MoveParams
from .components.observations import OBSERVATIONS
from .rng import Rng


@dataclass
class StepInfo:
    """1 ステップで何が起きたか（集計・テスト用）。配列は全てステップ開始時の個体番号順。"""

    n_acting: int
    groups: np.ndarray          # ステップ開始時の level（trait のときの集団分け用）
    has_neighbor: np.ndarray    # bool
    intent: np.ndarray          # bool, 周囲に相手が居て、譲渡の意思（trait=1 / 譲渡ビット=1）があった
    acted: np.ndarray           # bool, 譲渡の行為をした（意思あり かつ condition 成立。量は問わない）
    gave: np.ndarray            # bool, 実際にエネルギーを渡した（量 > 0）
    labels: list[str]           # 実際に行った移動のラベル
    energy_before: np.ndarray
    given: np.ndarray
    received: np.ndarray
    food_gain: np.ndarray
    damage: np.ndarray
    energy_after: np.ndarray    # 死亡・分裂処理の前
    died: np.ndarray            # bool
    cloned: np.ndarray          # bool
    death_ages: np.ndarray
    death_groups: np.ndarray
    food_consumed: int
    attacks: int
    food_before: np.ndarray     # ステップ開始時（食べる前・新しい餌が湧く前）の餌 [S, S]
    # エネルギー収支（集団全体のエネルギー E の変化 = 食べた餌 − 消費 − 攻撃 − clone_energy_lost + death_energy_removed）
    food_added: int = 0         # このステップの発生で実際に増えた餌の量
    food_overwritten: int = 0   # 発生が既存の餌に重なって無駄になった量
    clone_energy_lost: float = 0.0     # 分裂（reset）で捨てられたエネルギー
    death_energy_removed: float = 0.0  # 死亡個体とともに消えた負のエネルギーの絶対値（集団全体の E はその分増える）
    # 飢餓エピソードの終わり（配列はステップ開始時の個体番号順。終わっていない個体は False / 0）
    starv_died: np.ndarray | None = None       # bool, このステップでエピソードが死亡で終わった
    starv_recovered: np.ndarray | None = None  # bool, このステップでエピソードが回復で終わった
    starv_recv: np.ndarray | None = None       # エピソード中に受け取った譲渡の合計
    starv_rescued: np.ndarray | None = None    # bool, 回復で終わり、譲渡がなければ死んでいた（影のエネルギー <= 死亡閾値）
    starv_birth: np.ndarray | None = None      # bool, エピソードが birth で始まった（False は fall）
    # 一生（誕生または前の分裂から、死亡・分裂まで）の終わり
    life_recv: np.ndarray | None = None        # 終わった一生で受け取った譲渡の合計（終わっていない個体は 0）
    life_rescued: np.ndarray | None = None     # bool, 分裂で終わり、譲渡がなければ途中で死んでいた


def neighbor_cell_table(size: int) -> list[list[list[tuple[int, int]]]]:
    """table[x][y] = (x, y) を中心とする 3x3 のセル（小さい盤面では重複を除く）。"""
    table = []
    for x in range(size):
        row = []
        for y in range(size):
            xs = list(dict.fromkeys((x + d) % size for d in (-1, 0, 1)))
            ys = list(dict.fromkeys((y + d) % size for d in (-1, 0, 1)))
            row.append([(nx, ny) for nx in xs for ny in ys])
        table.append(row)
    return table


class World:
    def __init__(self, cfg: dict, rng: Rng, *, populate: bool = True):
        self.cfg = cfg
        self.rng = rng
        self.size = int(cfg["world"]["field_size"])
        self.cells = neighbor_cell_table(self.size)

        self.obs_fns = [OBSERVATIONS[name] for name in cfg["observations"]]
        self.move_fns = [MOVES[name] for name in cfg["movement"]["actions"]]
        self.move_params = MoveParams(bool(cfg["movement"]["avoid_requires_target"]))
        self.n_move_bits = int(np.log2(len(self.move_fns)))
        self.source = cfg["altruism"]["source"]
        self.condition = alt.CONDITIONS[cfg["altruism"]["condition"]]
        self.n_outputs = self.n_move_bits + (1 if self.source == "gene" else 0)
        self.weight_shape = (self.n_outputs, len(self.obs_fns))
        # 出力ビット（上位から）-> 行動番号
        self.bit_values = np.array([2 ** (self.n_move_bits - 1 - k) for k in range(self.n_move_bits)])
        net = cfg["network"]
        self.weight_values = np.array(sorted(int(v) for v in net["weight_values"]), dtype=np.int64)
        self.activation = net["activation"]

        e = cfg["energy"]
        self.loss = float(e["loss_per_step"])
        self.death_threshold = float(e["death_threshold"])
        self.starvation_threshold = self.death_threshold + float(e["life_left"])
        self.clone_threshold = float(e["clone_threshold"])
        self.mutation_rate = float(cfg["reproduction"]["mutation_rate"])
        self.energy_mode = cfg["reproduction"]["energy_mode"]
        self.transfer_amount = float(cfg["transfer"]["amount"])
        self.transfer_cap = cfg["transfer"]["cap"]
        self.food_reward = float(cfg["food"]["reward"])
        self.food_durability = int(cfg["food"]["durability"])
        self.pred_cfg = cfg["predators"]
        self.predators_enabled = bool(self.pred_cfg["enabled"])

        # 個体の状態（個体 i の値 = 各配列の i 番目）
        self.pos = np.zeros((0, 2), dtype=np.int64)
        self.energy = np.zeros(0, dtype=float)
        self.age = np.zeros(0, dtype=np.int64)
        self.level = np.zeros(0, dtype=np.int64)
        self.ever_gave = np.zeros(0, dtype=bool)   # 生まれてから一度でも譲渡したか
        self.weights = np.zeros((0, *self.weight_shape), dtype=np.int64)
        # 飢餓エピソードの状態（集計用）
        self.ep_on = np.zeros(0, dtype=bool)        # エピソード中か
        self.ep_birth = np.zeros(0, dtype=bool)     # birth で始まったか
        self.ep_recv = np.zeros(0, dtype=float)     # エピソード中に受け取った譲渡の合計
        self.ep_shadow_min = np.zeros(0, dtype=float)  # min(E - ep_recv)
        self.life_recv = np.zeros(0, dtype=float)      # 今の一生で受け取った譲渡の合計
        self.life_shadow_min = np.zeros(0, dtype=float)  # min(E - life_recv)

        self.food = np.zeros((self.size, self.size), dtype=np.int64)
        self.predators = np.zeros((self.size, self.size), dtype=bool)
        self.predator_empty = np.zeros((self.size, self.size), dtype=np.int64)
        self.step_count = 0

        if populate:
            self._populate()

    # ------------------------------------------------------------------
    # 初期化
    # ------------------------------------------------------------------
    def _populate(self) -> None:
        n = int(self.cfg["world"]["initial_agents"])
        py = self.rng.py
        self.pos = np.array([(py.randrange(self.size), py.randrange(self.size)) for _ in range(n)],
                            dtype=np.int64).reshape(-1, 2)
        self.energy = np.zeros(n, dtype=float)
        self.age = np.zeros(n, dtype=np.int64)
        self.weights = self.rng.np.choice(self.weight_values, size=(n, *self.weight_shape)).astype(np.int64)
        self.level = np.zeros(n, dtype=np.int64)
        self.ever_gave = np.zeros(n, dtype=bool)
        if self.source == "trait":
            k = self.cfg["altruism"]["initial_altruists"]
            k = n if k == "all" else int(k)
            levels = np.array([1] * k + [0] * (n - k), dtype=np.int64)
            self.rng.np.shuffle(levels)
            self.level = levels
        self._reset_episodes(birth=True)
        self.spawn_food(float(self.cfg["food"]["initial_prob"]))
        if self.predators_enabled:
            self.spawn_predators(float(self.pred_cfg["initial_prob"]))

    def _reset_episodes(self, *, birth: bool) -> None:
        """今のエネルギーから飢餓エピソードの状態を作り直す（初期化用）。"""
        self.ep_on = self.energy <= self.starvation_threshold
        self.ep_birth = self.ep_on & birth
        self.ep_recv = np.zeros(len(self.energy))
        self.ep_shadow_min = self.energy.copy()
        self.life_recv = np.zeros(len(self.energy))
        self.life_shadow_min = self.energy.copy()

    def set_state(self, *, positions, energies=None, weights=None, levels=None, ages=None,
                  ever_gave=None, food=None, predators=None) -> None:
        """テストや解析のために状態を直接与える。"""
        positions = np.asarray(positions, dtype=np.int64).reshape(-1, 2)
        n = len(positions)
        self.pos = positions % self.size
        self.energy = np.zeros(n) if energies is None else np.asarray(energies, dtype=float)
        self.age = np.zeros(n, dtype=np.int64) if ages is None else np.asarray(ages, dtype=np.int64)
        self.level = np.zeros(n, dtype=np.int64) if levels is None else np.asarray(levels, dtype=np.int64)
        self.ever_gave = np.zeros(n, dtype=bool) if ever_gave is None else np.asarray(ever_gave, dtype=bool)
        if weights is None:
            self.weights = np.zeros((n, *self.weight_shape), dtype=np.int64)
        else:
            self.weights = np.asarray(weights, dtype=np.int64).reshape(n, *self.weight_shape)
        if food is not None:
            self.food = np.asarray(food, dtype=np.int64).copy()
        if predators is not None:
            self.predators = np.asarray(predators, dtype=bool).copy()
            self.predator_empty = np.zeros((self.size, self.size), dtype=np.int64)
        self._reset_episodes(birth=False)

    # ------------------------------------------------------------------
    # 環境
    # ------------------------------------------------------------------
    def spawn_food(self, prob: float) -> tuple[int, int]:
        """各セル独立に確率 prob で餌を置く（既にある餌は耐久値がリセットされる）。

        戻り値: (実際に増えた餌の量, 上書きで無駄になった量)。両者の和 = 発生セル数 × durability。
        """
        mask = self.rng.np.random((self.size, self.size)) < prob
        before = int(self.food[mask].sum())
        self.food[mask] = self.food_durability
        placed = int(mask.sum()) * self.food_durability
        return placed - before, before

    def spawn_predators(self, prob: float) -> None:
        """捕食者の居ないセルに確率 prob で捕食者を置く（重ならない）。"""
        trials = self.rng.np.random((self.size, self.size)) < prob
        new = trials & ~self.predators
        self.predators[new] = True
        self.predator_empty[new] = 0

    def update_predators(self) -> None:
        """周囲 3x3 に個体が居ない状態が empty_steps 続いた捕食者は消える。"""
        occupied = np.zeros((self.size, self.size), dtype=bool)
        if len(self.pos):
            occupied[self.pos[:, 0], self.pos[:, 1]] = True
        for px, py in np.argwhere(self.predators):
            nearby = any(occupied[c] for c in self.cells[px][py])
            if nearby:
                self.predator_empty[px, py] = 0
            else:
                self.predator_empty[px, py] += 1
                if self.predator_empty[px, py] >= int(self.pred_cfg["empty_steps"]):
                    self.predators[px, py] = False
                    self.predator_empty[px, py] = 0

    @property
    def population(self) -> int:
        return len(self.pos)

    # ------------------------------------------------------------------
    # 1 ステップ
    # ------------------------------------------------------------------
    def step(self) -> StepInfo:
        py = self.rng.py
        n = self.population
        size = self.size

        # 1. スナップショット
        pos0 = [tuple(p) for p in self.pos.tolist()]
        energy0 = self.energy.copy()
        e0 = energy0.tolist()
        level0 = self.level.copy()
        lv0 = level0.tolist()
        eg0 = self.ever_gave.tolist()
        food0 = self.food.copy()
        food_l = food0.tolist()
        pred_l = self.predators.tolist() if self.predators_enabled else None
        occupied: dict = {}
        for i, cell in enumerate(pos0):
            occupied.setdefault(cell, []).append(i)
        starve = self.starvation_threshold

        # 2. 観測
        ctxs: list[Ctx] = []
        obs = np.zeros((n, len(self.obs_fns)), dtype=np.int64)
        for i, (x, y) in enumerate(pos0):
            cells = self.cells[x][y]
            others = [j for c in cells for j in occupied.get(c, ()) if j != i]
            food_cells = [c for c in cells if food_l[c[0]][c[1]] > 0]
            pred_cells = [c for c in cells if pred_l[c[0]][c[1]]] if pred_l is not None else []
            nb = py.choice(others) if others else None
            ctx = Ctx(
                index=i, x=x, y=y, size=size, cells=cells, others=others, neighbor=nb,
                food_cells=food_cells,
                food_target=py.choice(food_cells) if food_cells else None,
                predator_cells=pred_cells,
                predator_target=py.choice(pred_cells) if pred_cells else None,
                random_dir=(py.choice((-1, 0, 1)), py.choice((-1, 0, 1))),
                energy=e0[i],
                starving=e0[i] <= starve,
                neighbor_energy=e0[nb] if nb is not None else None,
                neighbor_starving=nb is not None and e0[nb] <= starve,
                neighbor_level=lv0[nb] if nb is not None else 0,
                neighbor_ever_gave=nb is not None and eg0[nb],
                neighbor_pos=pos0[nb] if nb is not None else None,
                occupied=occupied, food=food_l, predators=pred_l,
            )
            ctxs.append(ctx)
            for k, fn in enumerate(self.obs_fns):
                obs[i, k] = fn(ctx)

        # 3. 出力ビット
        if n:
            sums = np.einsum("noi,ni->no", self.weights, obs)
            outputs = (sums > 0).astype(np.int64) if self.activation == "step" else sums % 2
        else:
            outputs = np.zeros((0, self.n_outputs), np.int64)
        action_ids = (outputs[:, : self.n_move_bits] @ self.bit_values).tolist() if n else []
        gene_bits = outputs[:, -1].tolist() if (n and self.source == "gene") else [0] * n

        # 4. 移動先と譲渡を決める
        dest: list[tuple[int, int]] = []
        labels: list[str] = []
        given = np.zeros(n)
        received = np.zeros(n)
        gave = np.zeros(n, dtype=bool)
        intent = np.zeros(n, dtype=bool)
        acted = np.zeros(n, dtype=bool)
        for i, ctx in enumerate(ctxs):
            d, label = self.move_fns[action_ids[i]](ctx, self.rng, self.move_params)
            dest.append(d)
            labels.append(label)
            wants = alt.wants_to_give(self.source, lv0[i], gene_bits[i])
            intent[i] = wants and ctx.neighbor is not None
            if wants and self.condition(ctx):
                acted[i] = True
                amount = alt.transfer_amount(self.transfer_amount, self.transfer_cap,
                                             e0[i], self.loss, self.death_threshold)
                if amount > 0:
                    given[i] += amount
                    received[ctx.neighbor] += amount
                    gave[i] = True

        # 5. 同時に移動
        new_pos = np.array(dest, dtype=np.int64).reshape(-1, 2)

        # 6. 捕食者の攻撃（移動後の位置で、各捕食者が周囲の 1 体をランダムに攻撃）
        damage = np.zeros(n)
        attacks = 0
        if self.predators_enabled and n:
            by_cell: dict = {}
            for i, d in enumerate(dest):
                by_cell.setdefault(d, []).append(i)
            for px, pyy in np.argwhere(self.predators).tolist():
                nearby = [i for c in self.cells[px][pyy] for i in by_cell.get(c, ())]
                if nearby:
                    damage[py.choice(nearby)] += float(self.pred_cfg["attack_cost"])
                    attacks += 1

        # 7. 餌の取り合い（同じセルに餌の残り回数より多く来たら抽選）
        food_gain = np.zeros(n)
        consumed = np.zeros_like(food0)
        claims: dict = {}
        for i, d in enumerate(dest):
            if food_l[d[0]][d[1]] > 0:
                claims.setdefault(d, []).append(i)
        for cell in sorted(claims):
            claimants = claims[cell]
            units = food_l[cell[0]][cell[1]]
            winners = claimants if len(claimants) <= units else py.sample(claimants, units)
            food_gain[winners] = self.food_reward
            consumed[cell] = len(winners)

        # 8. エネルギー更新
        energy_after = energy0 - self.loss - given + received + food_gain - damage
        age_after = self.age + 1

        # 利他レベルの更新（gene: 今回の出力ビットを記録 / trait: 固定 / none: 0）
        if self.source == "gene":
            new_level = np.array(gene_bits, dtype=np.int64)
        else:
            new_level = level0
        # 譲渡経験（一度 True になったら死ぬまで True。次ステップの other_ever_gave 観測に使う）
        # 量は問わず「譲渡の行為をした」で立てる（transfer.amount=0 の中立条件でも情報は同じにするため）
        new_ever_gave = self.ever_gave | acted

        # 9. 死亡と分裂
        died = energy_after <= self.death_threshold
        cloned = ~died & (energy_after >= self.clone_threshold)
        alive = ~died
        death_ages = age_after[died]
        death_groups = level0[died]

        parents = np.flatnonzero(cloned)
        parent_energy = energy_after.copy()
        clone_energy_lost = 0.0
        if self.energy_mode == "reset":
            clone_energy_lost = float(energy_after[parents].sum())   # 親子とも 0 から始めるので捨てられる
            parent_energy[parents] = 0.0
            child_energy = np.zeros(len(parents))
        else:  # split
            half = energy_after[parents] / 2.0
            parent_energy[parents] = half
            child_energy = half
        child_weights = self._mutate(self.weights[parents])

        # 飢餓エピソードの更新（集計用）
        starve_after = energy_after <= self.starvation_threshold
        in_ep = self.ep_on
        new_ep = ~in_ep & starve_after
        active = in_ep | new_ep
        ep_recv = np.where(in_ep, self.ep_recv + received, 0.0)
        shadow = energy_after - ep_recv
        ep_min = np.where(in_ep, np.minimum(self.ep_shadow_min, shadow), energy_after)
        ep_birth = in_ep & self.ep_birth
        st_died = active & died
        st_rec = active & ~died & ~starve_after
        next_on = active & ~st_died & ~st_rec
        # 分裂した親は飢餓ではない（E >= clone_threshold）。分裂後のエネルギーが飢餓なら birth のエピソードを始める
        next_birth = ep_birth.copy()
        next_recv = np.where(next_on, ep_recv, 0.0)
        next_min = ep_min.copy()
        child_on = child_energy <= self.starvation_threshold
        next_on[parents] = parent_energy[parents] <= self.starvation_threshold
        next_birth[parents] = next_on[parents]
        next_recv[parents] = 0.0
        next_min[parents] = parent_energy[parents]
        life_recv = self.life_recv + received
        life_min = np.minimum(self.life_shadow_min, energy_after - life_recv)
        life_ended = died | cloned
        life_rescued = cloned & (life_min <= self.death_threshold)
        life_recv_end = np.where(life_ended, life_recv, 0.0)
        next_life_recv = life_recv.copy()
        next_life_min = life_min.copy()
        next_life_recv[parents] = 0.0
        next_life_min[parents] = parent_energy[parents]
        # 子の利他レベル: trait は親から遺伝、gene は 0 から（まだ一度も行動していない）
        child_level = new_level[parents] if self.source == "trait" else np.zeros(len(parents), np.int64)

        self.pos = np.concatenate([new_pos[alive], new_pos[parents]])
        self.energy = np.concatenate([parent_energy[alive], child_energy])
        self.age = np.concatenate([age_after[alive], np.zeros(len(parents), np.int64)])
        self.level = np.concatenate([new_level[alive], child_level])
        # 子はまだ一度も譲渡していない
        self.ever_gave = np.concatenate([new_ever_gave[alive], np.zeros(len(parents), bool)])
        self.weights = np.concatenate([self.weights[alive], child_weights])
        self.ep_on = np.concatenate([next_on[alive], child_on])
        self.ep_birth = np.concatenate([next_birth[alive], child_on])
        self.ep_recv = np.concatenate([next_recv[alive], np.zeros(len(parents))])
        self.ep_shadow_min = np.concatenate([next_min[alive], child_energy])
        self.life_recv = np.concatenate([next_life_recv[alive], np.zeros(len(parents))])
        self.life_shadow_min = np.concatenate([next_life_min[alive], child_energy])

        # 10. 餌と捕食者
        self.food = food0 - consumed
        if self.predators_enabled:
            self.update_predators()
            self.spawn_predators(float(self.pred_cfg["step_prob"]))
        food_added, food_overwritten = self.spawn_food(float(self.cfg["food"]["step_prob"]))
        self.step_count += 1

        return StepInfo(
            n_acting=n, groups=level0, has_neighbor=np.array([c.neighbor is not None for c in ctxs], bool),
            intent=intent, acted=acted, gave=gave, labels=labels, energy_before=energy0, given=given, received=received,
            food_gain=food_gain, damage=damage, energy_after=energy_after, died=died, cloned=cloned,
            death_ages=death_ages, death_groups=death_groups,
            food_consumed=int(consumed.sum()), attacks=attacks, food_before=food0,
            food_added=food_added, food_overwritten=food_overwritten,
            clone_energy_lost=clone_energy_lost,
            death_energy_removed=float(-energy_after[died].sum()),
            starv_died=st_died, starv_recovered=st_rec, starv_recv=np.where(st_died | st_rec, ep_recv, 0.0),
            starv_rescued=st_rec & (ep_min <= self.death_threshold), starv_birth=(st_died | st_rec) & ep_birth,
            life_recv=life_recv_end, life_rescued=life_rescued,
        )

    def _mutate(self, weights: np.ndarray) -> np.ndarray:
        """各重みを確率 mutation_rate で「今の値以外の値」に一様に変える（2 値なら反転）。"""
        if len(weights) == 0:
            return weights.copy()
        flip = self.rng.np.random(weights.shape) < self.mutation_rate
        k = len(self.weight_values)
        idx = np.searchsorted(self.weight_values, weights)
        shift = self.rng.np.integers(1, k, size=weights.shape)   # 1..k-1 ずらす = 自分以外
        mutated = self.weight_values[(idx + shift) % k]
        return np.where(flip, mutated, weights)

    def genotype_codes(self) -> np.ndarray:
        """各個体の重み行列を 1 つの整数にする（weight_values の番号を k 進数で並べたもの、先頭が上位桁）。"""
        k = len(self.weight_values)
        idx = np.searchsorted(self.weight_values, self.weights.reshape(len(self.weights), -1))
        places = k ** np.arange(idx.shape[1] - 1, -1, -1, dtype=np.int64)
        return idx @ places if len(idx) else np.zeros(0, np.int64)

    def genotype_counts(self) -> dict[str, int]:
        """遺伝子型（重みを行順に並べた文字列）-> 個体数。負の重みがあるときは -1/0/1 を '-'/'0'/'+' で書く。"""
        sym = {-1: "-", 0: "0", 1: "+"} if self.weight_values.min() < 0 else {}
        counts: dict[str, int] = {}
        for w in self.weights.reshape(len(self.weights), -1):
            key = "".join(sym.get(v, str(v)) for v in w.tolist())
            counts[key] = counts.get(key, 0) + 1
        return counts
