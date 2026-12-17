"""設定ファイルの読み込み・重ね合わせ・検証・グリッド展開。

重ね合わせの順序（後ろが優先）:
    configs/base.yaml -> configs/models/<model>.yaml -> 実験ファイル -> --set による上書き
"""
from __future__ import annotations

import copy
import itertools
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PACKAGE_ROOT / "configs"
BASE_CONFIG = CONFIG_DIR / "base.yaml"
MODEL_DIR = CONFIG_DIR / "models"

# 値が自由な辞書（base に子キーを列挙しないもの）
FREE_FORM_KEYS = {"sweep"}


class ConfigError(ValueError):
    pass


def read_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def deep_merge(base: dict, override: dict, *, path: str = "", strict: bool = True) -> dict:
    """override を base に再帰的に重ねた新しい辞書を返す。リストは丸ごと置き換える。"""
    result = copy.deepcopy(base)
    for key, value in override.items():
        full = f"{path}{key}"
        if strict and key not in result:
            raise ConfigError(f"unknown config key: '{full}' (base.yaml に存在しないキー)")
        if (
            key not in FREE_FORM_KEYS
            and isinstance(result.get(key), dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge(result[key], value, path=f"{full}.", strict=strict)
        else:
            result[key] = copy.deepcopy(value)
    return result


def parse_override(text: str) -> dict:
    """'a.b.c=値' を {'a': {'b': {'c': 値}}} に変換する。値は YAML として解釈する。"""
    if "=" not in text:
        raise ConfigError(f"override must look like key=value: {text!r}")
    key, raw = text.split("=", 1)
    return nested_from_dotted(key.strip(), yaml.safe_load(raw))


def nested_from_dotted(dotted: str, value: Any) -> dict:
    out: dict = {}
    cursor = out
    parts = dotted.split(".")
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value
    return out


def get_dotted(cfg: dict, dotted: str) -> Any:
    cursor = cfg
    for part in dotted.split("."):
        cursor = cursor[part]
    return cursor


def load_config(
    experiment: str | Path | dict | None = None,
    overrides: list[str] | None = None,
) -> dict:
    """設定を重ね合わせて検証済みの辞書を返す。

    experiment: 実験 YAML のパス、または同じ形の辞書、または None（base のみ）
    overrides : ["simulation.total_steps=1000", ...]
    """
    base = read_yaml(BASE_CONFIG)
    if experiment is None:
        exp: dict = {}
    elif isinstance(experiment, dict):
        exp = copy.deepcopy(experiment)
    else:
        exp = read_yaml(experiment)

    override_layers = [parse_override(o) for o in (overrides or [])]

    # model は実験ファイルまたは --set model=... で決まる
    model_name = exp.get("model")
    for layer in override_layers:
        model_name = layer.get("model", model_name)

    cfg = base
    if model_name:
        model_path = MODEL_DIR / f"{model_name}.yaml"
        if not model_path.exists():
            raise ConfigError(f"model preset not found: {model_path}")
        cfg = deep_merge(cfg, read_yaml(model_path))
        cfg["model"] = model_name
    cfg = deep_merge(cfg, exp)
    for layer in override_layers:
        cfg = deep_merge(cfg, layer)

    validate(cfg, base)
    return cfg


# ---------------------------------------------------------------------------
# 検証
# ---------------------------------------------------------------------------

def _check_types(cfg: dict, base: dict, path: str = "") -> None:
    for key, ref in base.items():
        full = f"{path}{key}"
        if key in FREE_FORM_KEYS or ref is None:
            continue
        value = cfg[key]
        if isinstance(ref, dict):
            if not isinstance(value, dict):
                raise ConfigError(f"'{full}' must be a mapping")
            _check_types(value, ref, f"{full}.")
        elif isinstance(ref, bool):
            if not isinstance(value, bool):
                raise ConfigError(f"'{full}' must be true/false, got {value!r}")
        elif isinstance(ref, int):
            # initial_altruists は "all" も許す
            if full == "altruism.initial_altruists" and value == "all":
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"'{full}' must be an integer, got {value!r}")
        elif isinstance(ref, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"'{full}' must be a number, got {value!r}")
        elif isinstance(ref, str):
            if not isinstance(value, str):
                raise ConfigError(f"'{full}' must be a string, got {value!r}")
        elif isinstance(ref, list):
            if not isinstance(value, list):
                raise ConfigError(f"'{full}' must be a list, got {value!r}")


def validate(cfg: dict, base: dict | None = None) -> None:
    from .components import altruism, movement, observations

    base = base if base is not None else read_yaml(BASE_CONFIG)
    # sweep の値をそれぞれ当てはめても型が正しいか確認する
    sweep = cfg.get("sweep") or {}
    if not isinstance(sweep, dict):
        raise ConfigError("'sweep' must be a mapping of dotted keys to lists")
    for key, values in sweep.items():
        if not isinstance(values, list) or not values:
            raise ConfigError(f"sweep '{key}' must be a non-empty list")
        try:
            get_dotted(base, key)
        except (KeyError, TypeError):
            raise ConfigError(f"sweep key '{key}' does not exist in base.yaml") from None

    for _, _, resolved in expand_conditions(cfg, validate_each=False):
        _check_types(resolved, base)
        _check_semantics(resolved, observations, movement, altruism)


def _check_semantics(cfg, observations, movement, altruism) -> None:
    sim = cfg["simulation"]
    if sim["total_steps"] < 1:
        raise ConfigError("simulation.total_steps must be >= 1")
    if not 1 <= sim["eval_start_step"] <= sim["total_steps"]:
        raise ConfigError("simulation.eval_start_step must be within [1, total_steps]")
    if sim["record_runs"] not in ("all", "first"):
        raise ConfigError("simulation.record_runs must be 'all' or 'first'")
    if cfg["world"]["field_size"] < 1:
        raise ConfigError("world.field_size must be >= 1")
    if cfg["food"]["durability"] <= 0:
        raise ConfigError("food.durability must be a positive integer")
    for key in ("food.initial_prob", "food.step_prob", "reproduction.mutation_rate",
                "predators.initial_prob", "predators.step_prob"):
        if not 0.0 <= get_dotted(cfg, key) <= 1.0:
            raise ConfigError(f"{key} must be within [0, 1]")
    if cfg["energy"]["clone_threshold"] <= cfg["energy"]["death_threshold"]:
        raise ConfigError("energy.clone_threshold must be greater than energy.death_threshold")
    if cfg["reproduction"]["energy_mode"] not in ("reset", "split"):
        raise ConfigError("reproduction.energy_mode must be 'reset' or 'split'")

    net = cfg["network"]
    if net["activation"] not in ("step", "parity"):
        raise ConfigError("network.activation must be 'step' or 'parity'")
    wv = net["weight_values"]
    if (len(wv) < 2 or len(set(wv)) != len(wv)
            or any(isinstance(v, bool) or not isinstance(v, int) for v in wv)):
        raise ConfigError("network.weight_values must be a list of at least 2 distinct integers")

    for name in cfg["observations"]:
        if name not in observations.OBSERVATIONS:
            raise ConfigError(f"unknown observation '{name}'. available: {sorted(observations.OBSERVATIONS)}")
    actions = cfg["movement"]["actions"]
    n = len(actions)
    if n < 2 or n & (n - 1):
        raise ConfigError("movement.actions must have 2, 4, 8, ... entries")
    for name in actions:
        if name not in movement.MOVES:
            raise ConfigError(f"unknown movement action '{name}'. available: {sorted(movement.MOVES)}")

    alt = cfg["altruism"]
    if alt["source"] not in altruism.SOURCES:
        raise ConfigError(f"altruism.source must be one of {altruism.SOURCES}")
    if alt["condition"] not in altruism.CONDITIONS:
        raise ConfigError(f"unknown altruism.condition. available: {sorted(altruism.CONDITIONS)}")
    ia = alt["initial_altruists"]
    if ia != "all" and not 0 <= ia <= cfg["world"]["initial_agents"]:
        raise ConfigError("altruism.initial_altruists must be 'all' or within [0, world.initial_agents]")
    if cfg["transfer"]["cap"] not in ("none", "available"):
        raise ConfigError("transfer.cap must be 'none' or 'available'")
    if cfg["transfer"]["amount"] < 0:
        raise ConfigError("transfer.amount must be >= 0")
    if cfg["predators"]["empty_steps"] < 1:
        raise ConfigError("predators.empty_steps must be >= 1")
    uses_predators = "predator" in cfg["observations"] or any("predator" in a for a in actions)
    if uses_predators and not cfg["predators"]["enabled"]:
        raise ConfigError("predator observation/actions are used but predators.enabled is false")


# ---------------------------------------------------------------------------
# グリッド展開
# ---------------------------------------------------------------------------

def expand_conditions(cfg: dict, *, validate_each: bool = True):
    """sweep の直積を展開し、(condition_id, {dotted_key: value}, resolved_cfg) を返す。"""
    sweep = cfg.get("sweep") or {}
    keys = list(sweep)
    combos = list(itertools.product(*(sweep[k] for k in keys))) if keys else [()]
    out = []
    for cond_id, values in enumerate(combos):
        params = dict(zip(keys, values))
        resolved = copy.deepcopy(cfg)
        resolved["sweep"] = {}
        for key, value in params.items():
            resolved = deep_merge(resolved, nested_from_dotted(key, value))
        if validate_each:
            validate(resolved)
        out.append((cond_id, params, resolved))
    return out
