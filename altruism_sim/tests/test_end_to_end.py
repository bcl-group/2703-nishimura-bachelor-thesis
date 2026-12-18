import json

import pandas as pd
import yaml

from altsim.config import load_config
from altsim.results import load_results
from altsim.runner import run_experiment


def test_run_experiment_writes_standard_files(tmp_path):
    cfg = load_config({"model": "mixed_altruists", "experiment_name": "e2e",
                       "sweep": {"energy.death_threshold": [-20, -5]}},
                      ["simulation.total_steps=300", "simulation.eval_start_step=101",
                       "simulation.num_runs=2", "simulation.record_every=100",
                       "simulation.record_genotypes=true", "simulation.record_maps=true"])
    out = run_experiment(cfg, out_dir=tmp_path / "res", workers=2, progress=False)
    for name in ("config_resolved.yaml", "meta.json", "runs.csv", "summary.csv", "timeseries.csv", "genotypes.csv"):
        assert (out / name).exists(), name
    runs = pd.read_csv(out / "runs.csv")
    assert len(runs) == 4
    assert {"energy.death_threshold", "population_mean", "alt_population_mean", "non_population_mean",
            "altruism_rate_mean", "rate_random_mean", "is_extinct"} <= set(runs.columns)
    summary = pd.read_csv(out / "summary.csv")
    assert summary["total_runs"].tolist() == [2, 2]
    # 保存された設定から同じ設定が復元できる
    assert yaml.safe_load((out / "config_resolved.yaml").read_text()) == cfg
    assert json.loads((out / "meta.json").read_text())["n_tasks"] == 4

    r = load_results(out)
    assert r.sweep_keys == ["energy.death_threshold"]
    assert set(r.timeseries["step"]) <= {1, 100, 200, 300}
    assert r.timeseries.groupby(["condition_id", "run_id"])["step"].min().eq(1).all()
    assert {"intent_rate", "alt_intent_rate", "w_move0_food_m1", "w_move0_food_p1"} <= set(r.timeseries.columns)
    assert {"intent_rate_mean", "eat_rate_mean", "neighbor_rate_mean", "food_eaten_mean", "food_eaten_share_mean", "food_wasted_share_mean",
            "births_mean", "clone_energy_lost_mean", "death_energy_removed_mean"} <= set(runs.columns)
    assert {"eat_rate", "neighbor_rate", "alt_eat_rate"} <= set(r.timeseries.columns)

    from altsim.results import load_maps
    m = load_maps(r, condition_id=0, run_id=0)
    assert m.pop_sum.shape[1:] == (10, 10)
    assert len(m.steps) == len(m.pop_sum) == len(m.food_sum)
    assert m.steps[0] == 1
    # 9 近傍の和を全マスで足すと、各個体・各餌が 9 回ずつ数えられる
    last = r.timeseries[(r.timeseries.condition_id == 0) & (r.timeseries.run_id == 0)].iloc[len(m.steps) - 1]
    assert m.pop_sum[-1].sum() == 9 * last["population"]
    assert m.food_pre_sum.shape == m.food_sum.shape
    from altsim.spatial import map_stats
    assert map_stats(m)["corr_pop_food_pre"].notna().any()
    assert m.genotypes.groupby("step")["count"].sum().iloc[-1] == last["population"]
