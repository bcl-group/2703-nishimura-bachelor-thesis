"""名前で選べる部品（観測・移動・利他行動）。新しい部品は各モジュールに @register で追加する。"""
from . import altruism, movement, observations
from .context import Ctx

__all__ = ["altruism", "movement", "observations", "Ctx"]
