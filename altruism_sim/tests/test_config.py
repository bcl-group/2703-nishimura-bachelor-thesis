import pytest

from altsim.config import ConfigError, expand_conditions, load_config
from conftest import MODELS, make_world

EXPECTED_SHAPES = {
    "no_altruism": (2, 4), "all_altruists": (2, 4), "mixed_altruists": (2, 4),
    "evolving_altruism": (3, 4),
    "evolving_altruism_partner_obs": (3, 5), "evolving_altruism_predators": (4, 5),
}


def test_base_loads():
    cfg = load_config()
    assert cfg["network"]["activation"] in ("step", "parity")


@pytest.mark.parametrize("model", MODELS)
def test_model_presets_build_expected_weight_shape(model):
    w = make_world(model, populate=True)
    assert w.weight_shape == EXPECTED_SHAPES[model]
    assert w.weights.shape == (20, *EXPECTED_SHAPES[model])


def test_layer_order_cli_wins():
    cfg = load_config({"model": "evolving_altruism", "energy": {"death_threshold": -20}},
                      ["energy.death_threshold=-7"])
    assert cfg["energy"]["death_threshold"] == -7
    assert cfg["altruism"]["source"] == "gene"   # model 由来
    assert cfg["food"]["reward"] == 1.0          # base 由来


def test_experiment_overrides_model():
    cfg = load_config({"model": "all_altruists", "altruism": {"initial_altruists": 3}})
    assert cfg["altruism"]["initial_altruists"] == 3
    assert cfg["altruism"]["condition"] == "starving_pair"


def test_unknown_key_is_error():
    with pytest.raises(ConfigError, match="unknown config key"):
        load_config({"energy": {"death_treshold": -5}})


def test_float_durability_is_error():
    with pytest.raises(ConfigError, match="food.durability"):
        load_config({"food": {"durability": 5.0}})


def test_unknown_component_is_error():
    with pytest.raises(ConfigError, match="unknown observation"):
        load_config({"observations": ["food", "smell"]})
    with pytest.raises(ConfigError, match="2, 4, 8"):
        load_config({"movement": {"actions": ["approach_food", "approach_other", "avoid_food"]}})


def test_predator_obs_requires_predators():
    with pytest.raises(ConfigError, match="predators.enabled"):
        load_config({"observations": ["food", "predator"]})


def test_sweep_expansion_and_validation():
    cfg = load_config({"sweep": {"energy.death_threshold": [-10, -5], "food.step_prob": [0.1, 0.2, 0.3]}})
    conds = expand_conditions(cfg)
    assert len(conds) == 6
    cid, params, resolved = conds[4]
    assert params == {"energy.death_threshold": -5, "food.step_prob": 0.2}
    assert resolved["energy"]["death_threshold"] == -5 and resolved["sweep"] == {}
    with pytest.raises(ConfigError, match="does not exist"):
        load_config({"sweep": {"energy.nope": [1]}})
    with pytest.raises(ConfigError):
        load_config({"sweep": {"food.durability": [3, 2.5]}})
