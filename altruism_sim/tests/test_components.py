import numpy as np
import pytest

from altsim.components.movement import torus_direction
from altsim.model import neighbor_cell_table
from conftest import empty_food, make_world


@pytest.mark.parametrize("src,dst,expected", [
    ((0, 0), (1, 0), (1, 0)),
    ((0, 0), (9, 9), (-1, -1)),     # 端をまたぐ方が近い
    ((0, 0), (0, 0), (0, 0)),
    ((2, 2), (8, 2), (-1, 0)),
    ((5, 5), (5, 3), (0, -1)),
])
def test_torus_direction(src, dst, expected):
    assert torus_direction(src, dst, 10) == expected


def test_neighbor_cells_unique_on_small_fields():
    assert len(neighbor_cell_table(1)[0][0]) == 1
    assert len(neighbor_cell_table(2)[0][0]) == 4
    t = neighbor_cell_table(10)
    assert set(t[0][0]) == {(x, y) for x in (9, 0, 1) for y in (9, 0, 1)}


def test_food_lottery_limits_winners(quiet):
    # 3 体が同じセルに居て、餌は 2 回分。重み 0 -> approach_food -> その場に留まる
    w = make_world("no_altruism", **quiet)
    food = empty_food(); food[4, 4] = 2
    w.set_state(positions=[(4, 4)] * 3, food=food)
    info = w.step()
    assert [tuple(p) for p in w.pos.tolist()] == [(4, 4)] * 3
    assert (info.food_gain > 0).sum() == 2
    assert info.food_consumed == 2 and w.food[4, 4] == 0


def test_food_all_eat_when_enough(quiet):
    w = make_world("no_altruism", **quiet)
    food = empty_food(); food[4, 4] = 3
    w.set_state(positions=[(4, 4)] * 2, food=food)
    info = w.step()
    assert (info.food_gain == 1.0).all() and w.food[4, 4] == 1


def test_approach_food_moves_one_cell(quiet):
    w = make_world("no_altruism", **quiet)
    food = empty_food(); food[5, 5] = 3
    w.set_state(positions=[(4, 4)], food=food)
    info = w.step()
    assert tuple(w.pos[0]) == (5, 5) and info.labels == ["approach_food"] and info.food_gain[0] == 1


def test_starving_pair_transfer(quiet):
    # all_altruists: 自分が飢餓でなく相手が飢餓なら 1 渡す。飢餓の側は渡さない
    w = make_world("all_altruists", **quiet, **{"energy.death_threshold": -50.0})
    w.set_state(positions=[(3, 3), (3, 3)], energies=[0.0, -46.0], levels=[1, 1])  # 飢餓ライン -45
    info = w.step()
    assert info.gave.tolist() == [True, False]
    assert info.given.tolist() == [1.0, 0.0] and info.received.tolist() == [0.0, 1.0]
    assert np.allclose(info.energy_after, [0.0 - 0.1 - 1.0, -46.0 - 0.1 + 1.0])


def test_no_transfer_when_neither_starving(quiet):
    w = make_world("all_altruists", **quiet)
    w.set_state(positions=[(3, 3), (3, 4)], energies=[0.0, 0.0], levels=[1, 1])
    assert not w.step().gave.any()


def test_non_altruist_trait_never_gives(quiet):
    w = make_world("mixed_altruists", **quiet)
    w.set_state(positions=[(3, 3), (3, 3)], energies=[0.0, -46.0], levels=[0, 1])
    assert not w.step().gave.any()


def gene_weights(n_agents, shape, give_on_other=True):
    """移動ビットは 0（approach_food）、最終行の譲渡ビット = 観測 other。"""
    w = np.zeros((n_agents, *shape), dtype=int)
    if give_on_other:
        w[:, -1, 1] = 1
    return w


def test_gene_gives_only_with_neighbor(quiet):
    w = make_world("evolving_altruism", **quiet)
    w.set_state(positions=[(1, 1), (1, 2), (7, 7)], weights=gene_weights(3, w.weight_shape))
    info = w.step()
    assert info.gave.tolist() == [True, True, False]
    assert info.given.sum() == info.received.sum() == 2.0
    # 次ステップの other_level 観測用に譲渡ビットが記録される
    assert w.level.tolist() == [1, 1, 0]


OLD_V4_3_OBS = "[food, other, other_level, self_starving, other_starving]"


def test_other_level_observation_uses_previous_bit(quiet):
    w = make_world("evolving_altruism_partner_obs", **quiet, observations=OLD_V4_3_OBS)
    # 旧 v4_3 の観測順: food, other, other_level, self_starving, other_starving
    # 譲渡ビット = other_level にする -> 相手の前回レベルが 1 のときだけ渡す
    weights = np.zeros((2, *w.weight_shape), dtype=int)
    weights[:, -1, 2] = 1
    w.set_state(positions=[(1, 1), (1, 1)], weights=weights, levels=[1, 0])
    info = w.step()
    # 個体 0 の相手は 1（level 0）-> 渡さない。個体 1 の相手は 0（level 1）-> 渡す
    assert info.gave.tolist() == [False, True]


def partner_obs_weights(n, shape):
    """evolving_altruism_partner_obs の観測順: food, other, other_ever_gave, self_starving, other_starving。
    移動ビットは 0（approach_food）、譲渡ビット = other_ever_gave。"""
    w = np.zeros((n, *shape), dtype=int)
    w[:, -1, 2] = 1
    return w


def test_other_ever_gave_observation(quiet):
    w = make_world("evolving_altruism_partner_obs", **quiet)
    w.set_state(positions=[(1, 1), (1, 1)], weights=partner_obs_weights(2, w.weight_shape),
                ever_gave=[True, False])
    info = w.step()
    # 個体 0 の相手は 1（譲渡経験なし）-> 渡さない。個体 1 の相手は 0（経験あり）-> 渡す
    assert info.gave.tolist() == [False, True]
    assert w.ever_gave.tolist() == [True, True]


def test_ever_gave_is_sticky_and_counts_only_actual_transfers(quiet):
    w = make_world("evolving_altruism", **quiet)
    # 個体 0, 1 は隣り合って譲渡する。個体 2 は譲渡ビットが 1 でも相手が居ないので譲渡しない
    weights = np.zeros((3, *w.weight_shape), dtype=int)
    weights[:, -1, 1] = 1          # 譲渡ビット = other
    weights[2, -1, 0] = 1          # 個体 2: 譲渡ビット = food（相手が居なくても 1 になる）
    food = empty_food()
    food[7, 7] = 3
    w.set_state(positions=[(1, 1), (1, 2), (7, 7)], weights=weights, food=food)
    w.step()
    assert w.level.tolist()[2] == 1           # 譲渡ビットは出した
    assert w.ever_gave.tolist() == [True, True, False]
    # 離れて相手が居なくなっても True のまま
    w.set_state(positions=[(1, 1), (5, 5)], weights=weights[:2], ever_gave=w.ever_gave[:2])
    w.step()
    assert w.ever_gave.tolist() == [True, True]


def test_child_starts_without_giving_experience(quiet):
    w = make_world("evolving_altruism", **quiet, **{"reproduction.mutation_rate": 0.0})
    w.set_state(positions=[(2, 2)], energies=[100.2], ever_gave=[True])
    w.step()
    assert w.ever_gave.tolist() == [True, False]


def test_transfer_cap_available(quiet):
    w = make_world("evolving_altruism", **quiet, **{"transfer.cap": "available", "energy.death_threshold": -50.0})
    w.set_state(positions=[(1, 1), (1, 1)], energies=[-49.5, 0.0], weights=gene_weights(2, w.weight_shape))
    info = w.step()
    assert info.given[0] == pytest.approx(0.4)   # -49.5 - 0.1 - (-50)
    assert info.given[1] == pytest.approx(1.0)


def test_transfer_uncapped_can_kill_donor(quiet):
    w = make_world("evolving_altruism", **quiet, **{"energy.death_threshold": -50.0})
    weights = gene_weights(2, w.weight_shape)
    weights[1] = 0                     # 個体 1 は渡さない
    w.set_state(positions=[(1, 1), (1, 1)], energies=[-49.5, 0.0], weights=weights)
    info = w.step()
    assert info.died.tolist() == [True, False]
    assert w.population == 1


def test_avoid_other_guard(quiet):
    # 行動表を全て avoid_other にして、単独個体に avoid_other を選ばせる
    guarded = make_world("no_altruism", **quiet, **{"movement.actions": "[avoid_other, avoid_other, avoid_other, avoid_other]"})
    guarded.set_state(positions=[(5, 5)])
    assert guarded.step().labels == ["random"]
    unguarded = make_world("evolving_altruism", **quiet, **{"movement.actions": "[avoid_other, avoid_other, avoid_other, avoid_other]",
                                                "movement.avoid_requires_target": False})
    unguarded.set_state(positions=[(5, 5)])
    assert unguarded.step().labels == ["avoid_other"]


def test_avoid_other_goes_to_free_cell(quiet):
    w = make_world("no_altruism", **quiet, **{"movement.actions": "[avoid_other, avoid_other, avoid_other, avoid_other]"})
    # 中心 (5,5) の周り 8 マスのうち (6,6) 以外に他個体を置く
    others = [(x, y) for x in (4, 5, 6) for y in (4, 5, 6) if (x, y) not in ((5, 5), (6, 6))]
    w.set_state(positions=[(5, 5)] + others)
    w.step()
    assert tuple(w.pos[0]) in {(5, 5), (6, 6)}  # 自分しか居ないセル（元の場所）か空きセル


def test_clone_reset_and_split(quiet):
    for mode, expected in (("reset", [0.0, 0.0]), ("split", [50.05, 50.05])):
        w = make_world("no_altruism", **quiet, **{"reproduction.energy_mode": mode, "reproduction.mutation_rate": 0.0})
        w.set_state(positions=[(2, 2)], energies=[100.2], weights=[[[1, 0, 1, 0], [0, 1, 1, 0]]])
        info = w.step()
        assert info.cloned.tolist() == [True]
        assert w.population == 2
        assert np.allclose(w.energy, expected)
        assert (w.weights[0] == w.weights[1]).all()
        assert tuple(w.pos[0]) == tuple(w.pos[1])
        assert w.age.tolist() == [1, 0]


def test_mutation_rate_one_flips_all(quiet):
    w = make_world("no_altruism", **quiet, **{"reproduction.mutation_rate": 1.0})
    parent = np.array([[1, 0, 1, 0], [0, 1, 1, 0]])
    w.set_state(positions=[(2, 2)], energies=[100.2], weights=[parent])
    w.step()
    assert (w.weights[1] == 1 - parent).all()


def test_trait_is_inherited(quiet):
    w = make_world("mixed_altruists", **quiet, **{"reproduction.mutation_rate": 1.0})
    w.set_state(positions=[(2, 2), (7, 7)], energies=[100.2, 100.2], levels=[1, 0])
    w.step()
    assert sorted(w.level.tolist()) == [0, 0, 1, 1]


def test_death_at_threshold(quiet):
    w = make_world("no_altruism", **quiet, **{"energy.death_threshold": -1.0})
    w.set_state(positions=[(0, 0), (5, 5)], energies=[-0.9, -0.8], ages=[7, 3])
    info = w.step()
    assert info.died.tolist() == [True, False]      # -1.0 <= -1.0 で死亡
    assert info.death_ages.tolist() == [8]


def test_predator_attack_and_expiry(quiet):
    w = make_world("evolving_altruism_predators", **quiet, **{"predators.step_prob": 0.0, "predators.initial_prob": 0.0,
                                       "movement.actions": "[stay, stay, stay, stay, stay, stay, stay, stay]"})
    preds = np.zeros((10, 10), bool); preds[2, 2] = True; preds[8, 8] = True
    w.set_state(positions=[(3, 3)], predators=preds)
    info = w.step()
    assert info.attacks == 1 and info.damage[0] == 3.0
    # (8,8) は周りに誰も居ないので 3 ステップで消える。(2,2) は残る
    w.step(); w.step()
    assert w.predators[2, 2] and not w.predators[8, 8]


def test_spawn_resets_durability():
    w = make_world("no_altruism", **{"food.step_prob": 1.0, "food.initial_prob": 0.0})
    food = empty_food(); food[0, 0] = 1
    w.set_state(positions=[], food=food)
    w.step()
    assert (w.food == 3).all()


def test_avoid_predator_guard(quiet):
    # evolving_altruism_predators: 捕食者の回避は v4_4 と同じく、周囲に捕食者が居るときだけ
    acts = "[" + ", ".join(["avoid_predator"] * 8) + "]"
    w = make_world("evolving_altruism_predators", **quiet, **{"predators.step_prob": 0.0, "predators.initial_prob": 0.0,
                                                           "movement.actions": acts})
    w.set_state(positions=[(5, 5)])
    assert w.step().labels == ["random"]
    preds = np.zeros((10, 10), bool); preds[4, 4] = True
    w.set_state(positions=[(5, 5)], predators=preds)
    info = w.step()
    assert info.labels == ["avoid_predator"]
    x, y = w.pos[0]
    assert (int(x), int(y)) != (4, 4)
