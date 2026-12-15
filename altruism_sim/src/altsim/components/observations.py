"""観測（ニューラルネットの入力、0/1）。

新しい観測を追加するには:
    @register("my_obs")
    def my_obs(ctx): return int(...)
と書き、設定の observations リストに "my_obs" を加えるだけでよい。
"""
from __future__ import annotations

from typing import Callable

from .context import Ctx

OBSERVATIONS: dict[str, Callable[[Ctx], int]] = {}


def register(name: str):
    def deco(fn):
        if name in OBSERVATIONS:
            raise ValueError(f"observation '{name}' is registered twice")
        OBSERVATIONS[name] = fn
        return fn
    return deco


@register("food")
def food(ctx: Ctx) -> int:
    """周囲 3x3 に餌があるか。"""
    return int(bool(ctx.food_cells))


@register("other")
def other(ctx: Ctx) -> int:
    """周囲 3x3（同じセルを含む）に他個体が居るか。"""
    return int(ctx.neighbor is not None)


@register("self_starving")
def self_starving(ctx: Ctx) -> int:
    """自分が飢餓状態か（energy <= death_threshold + life_left）。"""
    return int(ctx.starving)


@register("other_starving")
def other_starving(ctx: Ctx) -> int:
    """選ばれた相手が飢餓状態か。相手が居なければ 0。"""
    return int(ctx.neighbor_starving)


@register("other_level")
def other_level(ctx: Ctx) -> int:
    """選ばれた相手の利他レベル（gene: 前ステップの譲渡ビット / trait: 形質）。相手が居なければ 0。"""
    return int(ctx.neighbor_level)


@register("other_ever_gave")
def other_ever_gave(ctx: Ctx) -> int:
    """選ばれた相手が、生まれてから前のステップまでに一度でも実際に譲渡したか。相手が居なければ 0。"""
    return int(ctx.neighbor_ever_gave)


@register("predator")
def predator(ctx: Ctx) -> int:
    """周囲 3x3 に捕食者が居るか。"""
    return int(bool(ctx.predator_cells))
