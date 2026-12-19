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


def test_mutation_rate_one_flips_all_binary(quiet):
    w = make_world("no_altruism", **quiet, **{"reproduction.mutation_rate": 1.0,
                                              "network.weight_values": "[0, 1]", "network.activation": "parity"})
    parent = np.array([[1, 0, 1, 0], [0, 1, 1, 0]])
    w.set_state(positions=[(2, 2)], energies=[100.2], weights=[parent])
    w.step()
    assert (w.weights[1] == 1 - parent).all()


def test_ternary_mutation_always_changes_value_and_stays_in_range(quiet):
    w = make_world("evolving_altruism", **quiet, **{"reproduction.mutation_rate": 1.0})
    parents = np.random.default_rng(0).choice([-1, 0, 1], size=(500, *w.weight_shape))
    children = w._mutate(parents)
    assert (children != parents).all()
    assert np.isin(children, (-1, 0, 1)).all()
    # 今の値以外の 2 値がどちらも選ばれる
    for v in (-1, 0, 1):
        got = set(children[parents == v].tolist())
        assert got == {-1, 0, 1} - {v}


def test_initial_weights_are_ternary():
    w = make_world("evolving_altruism", populate=True, **{"world.initial_agents": 200})
    assert set(np.unique(w.weights).tolist()) == {-1, 0, 1}


def test_step_activation(quiet):
    # 譲渡の行: food -1, other +1 -> 餌も相手もあるとき Σ=0 で譲渡しない、相手だけなら Σ=1 で譲渡する
    w = make_world("evolving_altruism", **quiet)
    weights = np.zeros((4, *w.weight_shape), dtype=int)
    weights[:, -1, 0] = -1
    weights[:, -1, 1] = 1
    food = empty_food()
    food[1, 1] = 3
    w.set_state(positions=[(1, 1), (1, 2), (6, 6), (6, 7)], weights=weights, food=food)
    info = w.step()
    assert info.intent.tolist() == [False, False, True, True]
    assert info.gave.tolist() == [False, False, True, True]


def test_parity_activation(quiet):
    w = make_world("evolving_altruism", **quiet, **{"network.weight_values": "[0, 1]", "network.activation": "parity"})
    weights = np.zeros((2, *w.weight_shape), dtype=int)
    weights[:, -1, 0] = 1
    weights[:, -1, 1] = 1
    food = empty_food()
    food[1, 1] = 3
    w.set_state(positions=[(1, 1), (1, 2)], weights=weights, food=food)
    # food=1, other=1 -> 1+1 mod 2 = 0
    assert not w.step().intent.any()


def test_intent_requires_neighbor_but_not_condition(quiet):
    # mixed_altruists の condition は starving_pair。相手が飢餓でなくても意思は数える
    w = make_world("mixed_altruists", **quiet)
    w.set_state(positions=[(3, 3), (3, 3), (8, 8)], energies=[0.0, 0.0, 0.0], levels=[1, 0, 1])
    info = w.step()
    assert info.intent.tolist() == [True, False, False]
    assert not info.gave.any()


def test_neutral_transfer_moves_no_energy_but_sets_ever_gave(quiet):
    w = make_world("evolving_altruism_partner_obs", **quiet, **{"transfer.amount": 0.0})
    weights = np.zeros((2, *w.weight_shape), dtype=int)
    weights[:, -1, 1] = 1     # 譲渡ビット = other
    w.set_state(positions=[(1, 1), (1, 2)], weights=weights)
    info = w.step()
    assert info.intent.all() and info.acted.all()
    assert not info.gave.any()
    assert info.given.sum() == info.received.sum() == 0
    assert np.allclose(info.energy_after, -0.1)
    assert w.ever_gave.tolist() == [True, True]


def test_genotype_codes_roundtrip():
    from altsim.results import decode_genotype
    w = make_world("evolving_altruism", populate=True)
    codes = w.genotype_codes()
    n = w.weights[0].size
    for c, wt in zip(codes, w.weights):
        assert (decode_genotype(c, n) == wt.ravel()).all()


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
    assert (w.food == w.cfg["food"]["durability"]).all()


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


def test_neighborhood_sum_wraps_on_torus():
    from altsim.metrics import neighborhood_sum
    g = np.zeros((5, 5), dtype=int)
    g[0, 0] = 1
    g[4, 2] = 2
    s = neighborhood_sum(g)
    # (0,0) の 1 は (4,4),(4,0),(4,1),(0,4),(0,0),(0,1),(1,4),(1,0),(1,1) に入る
    expected = np.zeros((5, 5), dtype=int)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            expected[(0 + dx) % 5, (0 + dy) % 5] += 1
            expected[(4 + dx) % 5, (2 + dy) % 5] += 2
    assert (s == expected).all()
    assert s[4, 4] == 1 and s[0, 2] == 2 and s[0, 1] == 3


def test_spatial_frame_stats():
    from altsim.spatial import frame_stats
    pop = np.zeros((4, 4)); food = np.ones((4, 4)); food_pre = np.ones((4, 4))
    pop[0, 0] = 2; food[0, 0] = 3; food_pre[1, 1] = 5
    st = frame_stats(pop, food, food_pre)
    assert st["corr_pop_food"] == pytest.approx(1.0)
    # 個体の居る場所の餌 3 / 盤面平均 (15+3)/16
    assert st["food_exposure_ratio"] == pytest.approx(3 / (18 / 16))
    assert st["food_exposure_ratio_pre"] == pytest.approx(1 / (20 / 16))
    assert st["pop_vmr"] == pytest.approx(np.var(pop) / np.mean(pop))
    uniform = frame_stats(np.ones((4, 4)), food)
    assert uniform["pop_cv"] == 0 and np.isnan(uniform["corr_pop_food"]) and np.isnan(uniform["corr_pop_food_pre"])


def test_pop_vmr_is_about_one_for_random_placement():
    from altsim.metrics import neighborhood_sum
    from altsim.spatial import frame_stats
    rng = np.random.default_rng(0)
    size, n = 20, 80
    vals = []
    for _ in range(300):
        counts = np.zeros((size, size), int)
        np.add.at(counts, (rng.integers(0, size, n), rng.integers(0, size, n)), 1)
        vals.append(frame_stats(neighborhood_sum(counts), np.ones((size, size)))["pop_vmr"])
    assert np.mean(vals) == pytest.approx(1 - 9 / size**2, abs=0.03)


def test_pop_vmr_rel_is_about_one_on_both_boards():
    from altsim.metrics import neighborhood_sum
    from altsim.spatial import frame_stats
    rng = np.random.default_rng(1)
    for size, n in ((10, 20), (20, 80)):
        vals = []
        for _ in range(400):
            counts = np.zeros((size, size), int)
            np.add.at(counts, (rng.integers(0, size, n), rng.integers(0, size, n)), 1)
            vals.append(frame_stats(neighborhood_sum(counts), np.ones((size, size)))["pop_vmr_rel"])
        assert np.mean(vals) == pytest.approx(1.0, abs=0.04), size


def test_spawn_food_reports_added_and_overwritten():
    w = make_world("no_altruism", **{"food.initial_prob": 0.0})
    w.food = empty_food(); w.food[0, 0] = 2
    added, over = w.spawn_food(1.0)            # 全セルに発生
    d = w.cfg["food"]["durability"]
    assert over == 2
    assert added == 100 * d - 2
    assert (w.food == d).all()


def test_budget_identity_on_clone_and_death(quiet):
    w = make_world("no_altruism", **quiet, **{"reproduction.mutation_rate": 0.0, "energy.death_threshold": -50.0})
    w.set_state(positions=[(2, 2), (7, 7)], energies=[100.2, -49.95])
    info = w.step()
    assert info.cloned.tolist() == [True, False] and info.died.tolist() == [False, True]
    assert info.clone_energy_lost == pytest.approx(100.1)
    assert info.death_energy_removed == pytest.approx(50.05)


def test_map_stats_vectorised_matches_frame_stats():
    from altsim.metrics import neighborhood_sum
    from altsim.results import Maps
    from altsim.spatial import frame_stats, map_stats
    rng = np.random.default_rng(3)
    T, size = 6, 10
    pops, foods, pres = [], [], []
    for t in range(T):
        c = np.zeros((size, size), int)
        if t != 2:     # 記録 2 は全滅（個体 0）
            np.add.at(c, (rng.integers(0, size, 15), rng.integers(0, size, 15)), 1)
        pops.append(neighborhood_sum(c))
        foods.append(neighborhood_sum(rng.integers(0, 4, (size, size))))
        pres.append(neighborhood_sum(rng.integers(0, 4, (size, size))))
    m = Maps(steps=np.arange(T), pop_sum=np.array(pops), food_sum=np.array(foods),
             food_pre_sum=np.array(pres), genotypes=None)
    df = map_stats(m)
    for t in range(T):
        ref = frame_stats(pops[t], foods[t], pres[t])
        for k, v in ref.items():
            got = df.loc[t, k]
            assert (np.isnan(v) and np.isnan(got)) or got == pytest.approx(v), (t, k)


def _sweep_series(values, every=1000):
    import pandas as pd
    steps = np.arange(1, len(values) + 1) * every
    return pd.DataFrame({"step": steps, "rate_avoid_other": values})


def test_detect_sweep_finds_single_sweep():
    from altsim.sweeps import detect_sweep
    rng = np.random.default_rng(0)
    v = np.r_[np.zeros(300), np.linspace(0, 0.58, 50), np.full(400, 0.58)] + rng.normal(0, 0.02, 750)
    d = detect_sweep(_sweep_series(np.clip(v, 0, 1)))
    assert d["swept"] and d["n_up_crossings"] == 1 and not d["in_progress_at_end"]
    assert 280_000 <= d["onset_step"] <= 310_000      # 立ち上がりは記録 300 付近
    assert 330_000 <= d["complete_step"] <= 360_000    # 0.8 x plateau に達するのは記録 340 付近


def test_detect_sweep_none_and_in_progress():
    from altsim.sweeps import detect_sweep
    d = detect_sweep(_sweep_series(np.zeros(500)))
    assert not d["swept"] and not d["in_progress_at_end"]
    v = np.r_[np.zeros(480), np.linspace(0, 0.4, 20)]      # 最後に上がり始めた
    d = detect_sweep(_sweep_series(v))
    assert not d["swept"] and d["in_progress_at_end"]


def test_detect_sweep_reverted_is_not_swept():
    from altsim.sweeps import detect_sweep
    v = np.r_[np.zeros(100), np.full(200, 0.58), np.zeros(200)]   # 置き換わったが元に戻った
    d = detect_sweep(_sweep_series(v))
    assert not d["swept"] and d["n_up_crossings"] == 1


def test_add_generations_and_censored_rate():
    import pandas as pd
    from altsim.sweeps import add_generations, sweep_rate
    sw = pd.DataFrame({
        "population_mean": [15.0, 15.0, 15.0, 15.0], "births_mean": [0.0005] * 4,     # gen_time = 30000
        "death_age_mean": [1.0] * 4, "is_extinct": [False] * 4, "extinct_step": [np.nan] * 4,
        "swept": [True, True, False, True], "onset_step": [300_000, 3_000, np.nan, 600_000],
        "complete_step": [390_000, 90_000, np.nan, 690_000],
    })
    g = add_generations(sw, eval_start=500_001, total_steps=1_000_000)
    assert g["gen_time"].tolist() == [30000.0] * 4
    assert g.loc[0, "wait_gen"] == pytest.approx(10) and g.loc[0, "duration_gen"] == pytest.approx(3)
    assert g.loc[2, "total_generations"] == pytest.approx(1_000_000 / 30000)
    assert g.loc[0, "eval_generations"] == pytest.approx(500_000 / 30000)
    assert g["from_start"].tolist() == [False, True, False, False]
    r = sweep_rate(g)            # from_start（試行 1）を除く: 2 回 / (10 + 33.33 + 20) 世代
    assert r["n_events"] == 2 and r["sweep_rate_per_gen"] == pytest.approx(2 / (10 + 1_000_000 / 30000 + 20))
    assert r["rate_lo"] < r["sweep_rate_per_gen"] < r["rate_hi"]


# --------------------------------------------------------------------------- 飢餓エピソード

def test_starvation_episode_ends_in_death(quiet):
    w = make_world("no_altruism", **quiet, **{"energy.death_threshold": -50.0})
    w.set_state(positions=[(2, 2)], energies=[-49.95])     # 飢餓（<= -45）で始まる。fall 扱い
    assert w.ep_on.tolist() == [True] and w.ep_birth.tolist() == [False]
    info = w.step()
    assert info.died.tolist() == [True]
    assert info.starv_died.tolist() == [True] and info.starv_recovered.tolist() == [False]
    assert info.starv_birth.tolist() == [False] and info.starv_recv.tolist() == [0.0]


def test_starvation_episode_rescued_by_transfer(quiet):
    """3x3 盤面なので 2 体は常に近傍。A（飢餓でない）が毎ステップ B（飢餓）に 1 渡す。
    B: E = -49.95 + 0.9k、影のエネルギー = -49.95 - 0.1k は k=1 で死亡閾値 -50 を下回る -> 救済。"""
    w = make_world("all_altruists", **quiet, **{"energy.death_threshold": -50.0, "world.field_size": 3})
    w.set_state(positions=[(0, 0), (1, 1)], energies=[50.0, -49.95], levels=[1, 1])
    for k in range(1, 7):
        info = w.step()
        assert not info.died.any()
        if k < 6:
            assert w.ep_on.tolist() == [False, True]
            assert not info.starv_recovered.any()
    assert info.starv_recovered.tolist() == [False, True]
    assert info.starv_rescued.tolist() == [False, True]
    assert info.starv_recv[1] == pytest.approx(6.0)
    assert w.ep_on.tolist() == [False, False]


def test_recovery_by_food_is_not_rescue(quiet):
    w = make_world("no_altruism", **quiet, **{"energy.death_threshold": -50.0, "world.field_size": 3,
                                              "food.reward": 10.0})
    food = np.full((3, 3), 5)
    w.set_state(positions=[(1, 1)], energies=[-46.0], food=food)
    info = w.step()                                      # どこへ動いても餌がある: -46 - 0.1 + 10 > -45
    assert info.starv_recovered.tolist() == [True] and info.starv_rescued.tolist() == [False]


def test_birth_episodes_after_clone(quiet):
    """死亡閾値 -0.5 では飢餓 = E <= 4.5 なので、分裂で 0 になった親子はすぐ飢餓（birth）。"""
    w = make_world("no_altruism", **quiet, **{"energy.death_threshold": -0.5, "reproduction.mutation_rate": 0.0})
    w.set_state(positions=[(2, 2)], energies=[100.2])
    assert w.ep_on.tolist() == [False]
    info = w.step()
    assert info.cloned.tolist() == [True] and not info.starv_died.any()
    assert w.ep_on.tolist() == [True, True] and w.ep_birth.tolist() == [True, True]
    for _ in range(5):
        info = w.step()
    assert info.died.tolist() == [True, True]            # 0 から 5 ステップで -0.5 に達して死亡
    assert info.starv_died.tolist() == [True, True] and info.starv_birth.tolist() == [True, True]


def test_birth_episodes_at_start():
    w = make_world("no_altruism", populate=True, **{"energy.death_threshold": -0.5})
    assert w.ep_on.all() and w.ep_birth.all()
    w = make_world("no_altruism", populate=True, **{"energy.death_threshold": -50.0})
    assert not w.ep_on.any()


@pytest.mark.parametrize("model", ["no_altruism", "all_altruists", "mixed_altruists", "evolving_altruism"])
def test_every_death_ends_a_starvation_episode(model):
    from altsim.runner import run_single
    from conftest import make_cfg
    cfg = make_cfg(model, **{"energy.death_threshold": -2.0, "simulation.total_steps": 6000,
                             "simulation.eval_start_step": 1, "simulation.record_every": 0})
    row = run_single(cfg)[0]
    assert row["starv_died"] == row["deaths"] > 0
    assert row["starv_eps"] == row["starv_died"] + row["starv_recovered"]
    assert row["starv_rescued"] <= row["starv_recovered"]
    assert row["starv_life_rescued"] <= row["starv_life_cloned"]
    assert row["starv_died_recv_any"] <= row["starv_recv_any"] <= row["starv_eps"]
    if model == "no_altruism":
        assert row["starv_recv_any"] == 0 and row["starv_rescued"] == 0
    if model == "mixed_altruists":
        assert row["alt_starv_eps"] + row["non_starv_eps"] == row["starv_eps"]


def test_transfer_given_is_reported():
    from altsim.runner import run_single
    from conftest import make_cfg
    cfg = make_cfg("all_altruists", **{"energy.death_threshold": -2.0, "simulation.total_steps": 3000,
                                       "simulation.eval_start_step": 1, "simulation.record_every": 1000})
    row, ts, _, _ = run_single(cfg)
    assert row["transfer_given_mean"] > 0 and "transfer_given" in ts[0]


def test_life_rescue_spans_fragmented_episodes(quiet):
    """B（飢餓）が A から 6 ステップもらって飢餓を抜ける。その後、B が分裂したときに、一生で見て
    「譲渡がなければ死んでいた」と判定される（エピソードが途中で終わっていても）。"""
    w = make_world("all_altruists", **quiet, **{"energy.death_threshold": -50.0, "world.field_size": 3,
                                                "reproduction.mutation_rate": 0.0})
    w.set_state(positions=[(0, 0), (1, 1)], energies=[50.0, -49.95], levels=[1, 1])
    for _ in range(6):
        info = w.step()
    assert info.starv_recovered[1]                       # エピソードは回復で終わった
    assert w.life_recv[1] == pytest.approx(6.0) and w.life_shadow_min[1] <= -50.0
    w.energy[1] = 100.2                                  # 一生の記録はそのままで、分裂させる
    info = w.step()
    assert info.cloned.tolist() == [False, True]
    assert info.life_rescued.tolist() == [False, True] and info.life_recv[1] == pytest.approx(6.0)
    assert w.life_recv.tolist() == [0.0, 0.0, 0.0]       # 親子とも新しい一生


def test_life_not_rescued_without_transfers(quiet):
    w = make_world("no_altruism", **quiet, **{"energy.death_threshold": -50.0, "reproduction.mutation_rate": 0.0})
    w.set_state(positions=[(2, 2)], energies=[100.2])
    info = w.step()
    assert info.cloned.tolist() == [True] and info.life_rescued.tolist() == [False] and info.life_recv.tolist() == [0.0]
