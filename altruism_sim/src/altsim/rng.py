"""試行ごとに独立した乱数生成器。グローバルな random / np.random は使わない。"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np


@dataclass
class Rng:
    """1 試行で使う乱数の束。

    py: 1 個ずつの選択（近傍の個体を選ぶ等）用。Python の random.Random は小さな呼び出しが速い。
    np: 配列でまとめて引く用（餌の発生、突然変異など）。
    両方とも同じ SeedSequence から作るので、seed が同じなら結果は完全に一致する。
    """

    py: random.Random
    np: np.random.Generator
    entropy: tuple[int, ...]


def seed_key(base_seed: int, condition_id: int, run_id: int, share_across_conditions: bool) -> tuple[int, ...]:
    if share_across_conditions:
        return (int(base_seed), int(run_id))
    return (int(base_seed), int(condition_id), int(run_id))


def make_rng(key: tuple[int, ...]) -> Rng:
    ss = np.random.SeedSequence(list(key))
    child_py, child_np = ss.spawn(2)
    py_seed = int(child_py.generate_state(2, dtype=np.uint64)[0])
    return Rng(py=random.Random(py_seed), np=np.random.default_rng(child_np), entropy=tuple(key))
