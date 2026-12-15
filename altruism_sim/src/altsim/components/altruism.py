"""利他行動（エネルギー譲渡）を行うかの判定。

source（「譲渡したい」という意思がどこから来るか）:
    none  : 誰も譲渡しない
    trait : 個体の固定形質 level==1（子に遺伝。mixed_altruists / all_altruists）
    gene  : 重み行列の最終行の出力ビット（evolving_altruism*）
condition（意思があっても実際に譲渡する状況）は CONDITIONS に登録する。
"""
from __future__ import annotations

from typing import Callable

from .context import Ctx

SOURCES = ("none", "trait", "gene")

CONDITIONS: dict[str, Callable[[Ctx], bool]] = {}


def register(name: str):
    def deco(fn):
        if name in CONDITIONS:
            raise ValueError(f"altruism condition '{name}' is registered twice")
        CONDITIONS[name] = fn
        return fn
    return deco


@register("neighbor")
def neighbor(ctx: Ctx) -> bool:
    """周囲に他個体が居れば譲渡する。"""
    return ctx.neighbor is not None


@register("starving_pair")
def starving_pair(ctx: Ctx) -> bool:
    """自分は飢餓でなく、相手が飢餓のときだけ譲渡する。"""
    return ctx.neighbor is not None and not ctx.starving and ctx.neighbor_starving


def wants_to_give(source: str, level: int, gene_bit: int) -> bool:
    if source == "none":
        return False
    if source == "trait":
        return level == 1
    if source == "gene":
        return gene_bit == 1
    raise ValueError(source)


def transfer_amount(amount: float, cap: str, energy: float, loss: float, death_threshold: float) -> float:
    if cap == "none":
        return amount
    if cap == "available":
        return max(0.0, min(amount, energy - loss - death_threshold))
    raise ValueError(cap)
