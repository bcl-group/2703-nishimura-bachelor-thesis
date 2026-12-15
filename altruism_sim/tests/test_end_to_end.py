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
                       "simulation.record_genotypes=true"])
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
    assert set(r.timeseries["step"]) <= {100, 200, 300}
