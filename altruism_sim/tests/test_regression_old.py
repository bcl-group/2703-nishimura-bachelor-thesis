"""旧 project/ との統計的な比較（遅いので既定では実行しない: pytest -m slow）。"""
import math

import pytest

compare = pytest.importorskip("compare_with_old", reason="scripts/ を sys.path に入れて実行する")


@pytest.mark.slow
@pytest.mark.parametrize("model", ["no_altruism", "all_altruists", "mixed_altruists", "evolving_altruism"])
def test_matches_old_statistically(model):
    from concurrent.futures import ProcessPoolExecutor

    from altsim.config import load_config
    cfg = load_config({"model": model}, ["simulation.total_steps=20000", "simulation.eval_start_step=10001",
                                          "energy.death_threshold=-20", *compare.OLD_NETWORK])
    jobs = [(w, model, cfg, 2000 + s) for s in range(16) for w in ("old", "new")]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(compare._job, jobs))
    old = [r[3] for r in res if r[0] == "old" and not r[3]["extinct"]]
    new = [r[3] for r in res if r[0] == "new" and not r[3]["extinct"]]
    for m in ("population", "donors_per_agent"):
        t = compare.welch_t([x[m] for x in old], [x[m] for x in new])
        assert math.isnan(t) or abs(t) < 4, (m, t)
