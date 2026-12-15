"""1 個体・1 ステップ分の「周囲の様子」。全て ステップ開始時のスナップショット から作られる。"""
from __future__ import annotations

from dataclasses import dataclass

Cell = tuple[int, int]


@dataclass
class Ctx:
    index: int
    x: int
    y: int
    size: int                      # 盤面の一辺
    cells: list[Cell]              # 自分のセルを含む周囲 3x3（重複なし）
    others: list[int]              # 周囲 3x3 に居る自分以外の個体
    neighbor: int | None           # others からランダムに 1 体（観測・接近・譲渡の相手）
    food_cells: list[Cell]         # 周囲 3x3 の餌のあるセル
    food_target: Cell | None       # food_cells からランダムに 1 つ
    predator_cells: list[Cell]
    predator_target: Cell | None
    random_dir: tuple[int, int]    # ランダム移動に使う方向（-1/0/1, -1/0/1）
    energy: float
    starving: bool
    neighbor_energy: float | None
    neighbor_starving: bool
    neighbor_level: int
    neighbor_ever_gave: bool        # 相手がこれまでに一度でも譲渡したか
    neighbor_pos: Cell | None
    occupied: dict                 # セル -> そのセルに居る個体番号のリスト
    food: list                     # food[x][y] 餌の残り回数
    predators: list | None         # predators[x][y] 捕食者の有無

    def other_at(self, cell: Cell) -> bool:
        """そのセルに自分以外の個体が居るか。"""
        return any(j != self.index for j in self.occupied.get(cell, ()))
