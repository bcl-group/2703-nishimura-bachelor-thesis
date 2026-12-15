import pandas as pd

from altsim.config import load_config
from altsim.runner import build_tasks, run_single, run_tasks, summarize

SMALL = ["simulation.total_steps=600", "simulation.eval_start_step=301", "simulation.record_every=100",
         "simulation.num_runs=2"]


def small_cfg(**extra):
    exp = {"model": "evolving_altruism", "sweep": {"energy.death_threshold": [-20, -5]}, **extra}
    return load_config(exp, SMALL)


def test_same_seed_same_result():
    cfg = load_config({"model": "all_altruists"}, SMALL)
    a = run_single(cfg, 0, 3)
    b = run_single(cfg, 0, 3)
    assert a == b


def test_different_runs_differ():
    cfg = load_config({"model": "all_altruists"}, SMALL)
    assert run_single(cfg, 0, 0)[1] != run_single(cfg, 0, 1)[1]


def test_serial_equals_parallel():
    cfg = small_cfg()
    tasks = build_tasks(cfg)
    r1, t1, _ = run_tasks(tasks, workers=1, progress=False)
    r2, t2, _ = run_tasks(tasks, workers=2, progress=False)
    drop = ["seconds"]
    pd.testing.assert_frame_equal(r1.drop(columns=drop), r2.drop(columns=drop))
    pd.testing.assert_frame_equal(t1, t2)


def test_seed_sharing_switch():
    shared = build_tasks(small_cfg())
    assert shared[0][0]["seed"]["share_across_conditions"] is True
    r, _, _ = run_tasks(shared, workers=1, progress=False)
    assert r.groupby("run_id")["seed"].nunique().max() == 1
    indep = build_tasks(small_cfg(seed={"share_across_conditions": False}))
    r, _, _ = run_tasks(indep, workers=1, progress=False)
    assert r.groupby("run_id")["seed"].nunique().min() == 2


def test_summary_counts_survivors():
    runs = pd.DataFrame({
        "condition_id": [0, 0, 1], "energy.death_threshold": [-5, -5, -1], "run_id": [0, 1, 0],
        "is_extinct": [False, True, True], "population_mean": [10.0, float("nan"), float("nan")],
    })
    s = summarize(runs, ["energy.death_threshold"])
    assert s["survived_runs"].tolist() == [1, 0]
    assert s["population_mean"].iloc[0] == 10.0
