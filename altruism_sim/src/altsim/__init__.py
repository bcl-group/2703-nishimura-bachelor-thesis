"""altsim: 血縁・互恵の情報を持たないエージェント集団における利他行動の進化シミュレーション。"""
from .config import load_config, expand_conditions
from .model import World

__all__ = ["load_config", "expand_conditions", "World"]
