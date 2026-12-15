"""移動行動。各関数は (移動先セル, ラベル) を返す。ラベルは行動割合の集計に使う。

新しい行動を追加するには:
    @register("my_move")
    def my_move(ctx, rng, params): ... return dest, "my_move"
と書き、設定の movement.actions に "my_move" を加える。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .context import Cell, Ctx

RANDOM = "random"


@dataclass(frozen=True)
class MoveParams:
    avoid_requires_target: bool


MOVES: dict[str, Callable] = {}


def register(name: str):
    def deco(fn):
        if name in MOVES:
            raise ValueError(f"movement '{name}' is registered twice")
        MOVES[name] = fn
        return fn
    return deco


def sign(v: int) -> int:
    return (v > 0) - (v < 0)


def torus_direction(src: Cell, target: Cell, size: int) -> tuple[int, int]:
    """トーラス上で src から target へ最短で近づく 1 マス分の方向（各成分 -1/0/1）。"""
    half = size // 2
    dx = (target[0] - src[0] + half) % size - half
    dy = (target[1] - src[1] + half) % size - half
    return sign(dx), sign(dy)


def step_toward(ctx: Ctx, target: Cell) -> Cell:
    dx, dy = torus_direction((ctx.x, ctx.y), target, ctx.size)
    return ((ctx.x + dx) % ctx.size, (ctx.y + dy) % ctx.size)


def random_step(ctx: Ctx) -> Cell:
    dx, dy = ctx.random_dir
    return ((ctx.x + dx) % ctx.size, (ctx.y + dy) % ctx.size)


def _approach(ctx: Ctx, target: Cell | None, label: str):
    if target is None:
        return random_step(ctx), RANDOM
    return step_toward(ctx, target), label


def _move_to_cell_where(ctx: Ctx, rng, ok: Callable[[Cell], bool], label: str):
    """周囲 3x3 のうち ok(cell) を満たすセルからランダムに選んで移動。無ければランダム移動。"""
    candidates = [c for c in ctx.cells if ok(c)]
    if not candidates:
        return random_step(ctx), RANDOM
    return step_toward(ctx, rng.py.choice(candidates)), label


# --- 接近 ---------------------------------------------------------------

@register("approach_food")
def approach_food(ctx, rng, params):
    return _approach(ctx, ctx.food_target, "approach_food")


@register("approach_other")
def approach_other(ctx, rng, params):
    return _approach(ctx, ctx.neighbor_pos, "approach_other")


@register("approach_predator")
def approach_predator(ctx, rng, params):
    return _approach(ctx, ctx.predator_target, "approach_predator")


# --- 回避（対象の居ないセルへ移動） ---------------------------------------------

@register("avoid_food")
def avoid_food(ctx, rng, params):
    if params.avoid_requires_target and not ctx.food_cells:
        return random_step(ctx), RANDOM
    return _move_to_cell_where(ctx, rng, lambda c: ctx.food[c[0]][c[1]] <= 0, "avoid_food")


@register("avoid_other")
def avoid_other(ctx, rng, params):
    if params.avoid_requires_target and ctx.neighbor is None:
        return random_step(ctx), RANDOM
    return _move_to_cell_where(ctx, rng, lambda c: not ctx.other_at(c), "avoid_other")


@register("avoid_predator")
def avoid_predator(ctx, rng, params):
    if params.avoid_requires_target and not ctx.predator_cells:
        return random_step(ctx), RANDOM
    return _move_to_cell_where(ctx, rng, lambda c: not ctx.predators[c[0]][c[1]], "avoid_predator")


def _has_object(ctx: Ctx, c: Cell) -> bool:
    return (
        ctx.food[c[0]][c[1]] > 0
        or ctx.other_at(c)
        or bool(ctx.predators is not None and ctx.predators[c[0]][c[1]])
    )


@register("go_empty")
def go_empty(ctx, rng, params):
    """餌・他個体・捕食者のどれも無いセルへ（旧 v4_2 の 110。現在のモデルでは未使用）。"""
    return _move_to_cell_where(ctx, rng, lambda c: not _has_object(ctx, c), "go_empty")


@register("go_object")
def go_object(ctx, rng, params):
    """何かが居るセルへ（旧 v4_2 の 111。現在のモデルでは未使用）。"""
    return _move_to_cell_where(ctx, rng, lambda c: _has_object(ctx, c), "go_object")


@register("random")
def random_move(ctx, rng, params):
    return random_step(ctx), RANDOM


@register("stay")
def stay(ctx, rng, params):
    return (ctx.x, ctx.y), "stay"
