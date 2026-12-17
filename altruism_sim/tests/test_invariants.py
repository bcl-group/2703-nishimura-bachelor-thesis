"""全モデルを短く走らせ、毎ステップ守られるべき性質を確認する。"""
import numpy as np
import pytest

from conftest import MODELS, make_world


def torus_dist(a, b, size):
    d = np.abs(a - b)
    return np.minimum(d, size - d).max(axis=1)


@pytest.mark.parametrize("model", MODELS)
def test_invariants(model):
    # 分裂と死亡が両方起きるよう、低い分裂ラインと浅い死亡ラインにする
    w = make_world(model, seed=1, populate=True, **{
        "energy.clone_threshold": 3.0, "energy.death_threshold": -3.0, "energy.life_left": 1.0,
        "food.step_prob": 0.05, "reproduction.energy_mode": "reset",
    })
    births = deaths = gifts = 0
    for _ in range(400):
        n = w.population
        if n == 0:
            break
        pos0 = w.pos.copy()
        alt0 = int((w.level == 1).sum())
        info = w.step()

        # エネルギー収支
        expected = info.energy_before - w.loss - info.given + info.received + info.food_gain - info.damage
        assert np.allclose(info.energy_after, expected)
        assert info.given.sum() == pytest.approx(info.received.sum())
        assert (info.given >= 0).all() and (info.received >= 0).all()
        assert (info.given[~info.gave] == 0).all()

        # 集団全体のエネルギー収支
        total_after = w.energy.sum()
        expected_total = (info.energy_before.sum() - w.loss * n + info.food_gain.sum() - info.damage.sum()
                          - info.clone_energy_lost + info.death_energy_removed)
        assert total_after == pytest.approx(expected_total)
        assert info.food_added >= 0 and info.food_overwritten >= 0
        assert (info.food_added + info.food_overwritten) % w.cfg["food"]["durability"] == 0

        # 餌
        assert (w.food >= 0).all() and (w.food <= w.cfg["food"]["durability"]).all()
        assert info.food_consumed == int((info.food_gain > 0).sum())

        # 個体数・位置
        assert w.population == n - info.died.sum() + info.cloned.sum()
        assert not (info.died & info.cloned).any()
        assert ((w.pos >= 0) & (w.pos < w.size)).all()
        survivors = w.pos[: n - info.died.sum()]
        assert (torus_dist(pos0[~info.died], survivors, w.size) <= 1).all()   # 1 マスしか動かない
        assert np.isin(w.weights, w.weight_values).all()
        assert (info.intent <= info.has_neighbor).all()
        assert (info.gave <= info.acted).all()
        assert np.isin(w.level, (0, 1)).all()

        # 死亡・分裂の判定
        assert (info.energy_after[info.died] <= w.death_threshold).all()
        assert (info.energy_after[~info.died] > w.death_threshold).all()
        assert (info.energy_after[info.cloned] >= w.clone_threshold).all()

        # trait は突然変異しない: 利他個体数 = 前 - 死亡 + 分裂
        if w.source == "trait":
            alt_died = int((info.died & (info.groups == 1)).sum())
            alt_born = int((info.cloned & (info.groups == 1)).sum())
            assert int((w.level == 1).sum()) == alt0 - alt_died + alt_born
        if w.source == "none":
            assert not info.gave.any()

        births += int(info.cloned.sum()); deaths += int(info.died.sum()); gifts += int(info.gave.sum())
    assert births > 0 and deaths > 0, "テスト設定で分裂と死亡の両方が起きていない"
    if model in ("all_altruists", "evolving_altruism", "evolving_altruism_predators"):
        assert gifts > 0
