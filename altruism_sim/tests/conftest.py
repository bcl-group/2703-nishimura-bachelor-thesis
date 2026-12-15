import sys
from pathlib import Path

import numpy as np
import pytest

from altsim.config import load_config
from altsim.model import World
from altsim.rng import make_rng

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

MODELS = [
    "no_altruism", "all_altruists", "mixed_altruists",
    "evolving_altruism",
    "evolving_altruism_partner_obs", "evolving_altruism_predators",
]


def make_cfg(model=None, **overrides):
    """overrides は {"energy.death_threshold": -5} のようなドット区切りキー。"""
    sets = [f"model={model}"] if model else []
    sets += [f"{k}={v}" for k, v in overrides.items()]  # 値は YAML として解釈される
    return load_config(None, sets)


def make_world(model=None, seed=0, populate=False, **overrides):
    cfg = make_cfg(model, **overrides)
    return World(cfg, make_rng((seed,)), populate=populate)


def empty_food(size=10):
    return np.zeros((size, size), dtype=int)


@pytest.fixture
def quiet():
    """餌・捕食者が新しく湧かない設定。"""
    return {"food.step_prob": 0.0, "food.initial_prob": 0.0}
