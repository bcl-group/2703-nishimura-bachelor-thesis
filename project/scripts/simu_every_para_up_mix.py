import argparse
import concurrent.futures
import csv
import itertools
import inspect
import json
import random
import time

from pathlib import Path
from decimal import Decimal

import numpy as np
import pandas as pd

from src.factory import get_agent_class, get_field_class

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def mean_and_std(total, squared_total, count):
    if count == 0:
        return np.nan, np.nan
    mean = total / count
    std = (
        np.sqrt(max(0.0, (squared_total - total * mean) / (count - 1)))
        if count > 1
        else np.nan
    )
    return mean, std


def run_single_simulation(
    field_class,
    param_combination,
    sim_config,
    fixed_params,
    run_id=0,
    time_series_records=None,
):
    total_steps = sim_config["total_steps"]
    eval_start_step = sim_config["eval_start_step"]
    base_seed = sim_config["base_seed"]

    seed = base_seed + run_id
    random.seed(seed)
    np.random.seed(seed)

    field_kwargs = {**fixed_params, **param_combination}
    field = field_class(**field_kwargs)

    # 全体集計用
    population_sum = 0
    population_squared_sum = 0
    altruism_rate_sum = 0
    altruism_rate_squared_sum = 0
    neighbor_steps = 0
    altruist_neighbor_steps = 0
    altruist_group_altruism_rate_sum = 0
    altruist_group_altruism_rate_squared_sum = 0

    close_feed_rate_sum = 0.0
    close_feed_rate_squared_sum = 0.0
    close_other_rate_sum = 0.0
    close_other_rate_squared_sum = 0.0
    away_feed_rate_sum = 0.0
    away_feed_rate_squared_sum = 0.0
    away_other_rate_sum = 0.0
    away_other_rate_squared_sum = 0.0
    random_move_rate_sum = 0.0
    random_move_rate_squared_sum = 0.0

    # 利他集団 (level == 1) 集計用
    alt_pop_sum = 0
    alt_pop_squared_sum = 0
    alt_active_steps = 0
    alt_close_feed_rate_sum = 0.0
    alt_close_feed_rate_squared_sum = 0.0
    alt_close_other_rate_sum = 0.0
    alt_close_other_rate_squared_sum = 0.0
    alt_away_feed_rate_sum = 0.0
    alt_away_feed_rate_squared_sum = 0.0
    alt_away_other_rate_sum = 0.0
    alt_away_other_rate_squared_sum = 0.0
    alt_random_move_rate_sum = 0.0
    alt_random_move_rate_squared_sum = 0.0

    # 非利他集団 (level == 0) 集計用
    non_alt_pop_sum = 0
    non_alt_pop_squared_sum = 0
    non_alt_active_steps = 0
    non_alt_close_feed_rate_sum = 0.0
    non_alt_close_feed_rate_squared_sum = 0.0
    non_alt_close_other_rate_sum = 0.0
    non_alt_close_other_rate_squared_sum = 0.0
    non_alt_away_feed_rate_sum = 0.0
    non_alt_away_feed_rate_squared_sum = 0.0
    non_alt_away_other_rate_sum = 0.0
    non_alt_away_other_rate_squared_sum = 0.0
    non_alt_random_move_rate_sum = 0.0
    non_alt_random_move_rate_squared_sum = 0.0

    # 比率 (altruist_ratio)
    alt_ratio_sum = 0.0
    alt_ratio_squared_sum = 0.0

    record_time_series = time_series_records is not None

    # 5000ステップ区間集計用
    interval_neighbor_count = 0
    interval_alt_neighbor_count = 0
    interval_altruism_count = 0
    interval_acting_agent_count = 0

    interval_close_feed_count = 0
    interval_close_other_count = 0
    interval_away_feed_count = 0
    interval_away_other_count = 0
    interval_random_move_count = 0

    interval_alt_acting_count = 0
    interval_alt_close_feed_count = 0
    interval_alt_close_other_count = 0
    interval_alt_away_feed_count = 0
    interval_alt_away_other_count = 0
    interval_alt_random_move_count = 0

    interval_non_alt_acting_count = 0
    interval_non_alt_close_feed_count = 0
    interval_non_alt_close_other_count = 0
    interval_non_alt_away_feed_count = 0
    interval_non_alt_away_other_count = 0
    interval_non_alt_random_move_count = 0

    alt_death_count = 0
    alt_death_age_sum = 0
    alt_death_age_squared_sum = 0

    non_alt_death_count = 0
    non_alt_death_age_sum = 0
    non_alt_death_age_squared_sum = 0

    def record_sample(sample_step):
        total_pop = len(field.agents)
        alt_pop = field.altruist_population
        non_alt_pop = field.non_altruist_population
        identifiers = {
            **param_combination,
            "run_id": run_id,
            "seed": seed,
            "step": sample_step,
        }
        if record_time_series:
            time_series_records.append({
                **identifiers,
                "population": total_pop,
                "altruist_population": alt_pop,
                "non_altruist_population": non_alt_pop,
                "altruist_ratio": alt_pop / total_pop if total_pop > 0 else None,
                "altruism_rate": interval_altruism_count / interval_neighbor_count if interval_neighbor_count > 0 else None,
                "altruist_group_altruism_rate": interval_altruism_count / interval_alt_neighbor_count if interval_alt_neighbor_count > 0 else None,
                "close_feed_rate": interval_close_feed_count / interval_acting_agent_count if interval_acting_agent_count > 0 else None,
                "close_other_rate": interval_close_other_count / interval_acting_agent_count if interval_acting_agent_count > 0 else None,
                "away_feed_rate": interval_away_feed_count / interval_acting_agent_count if interval_acting_agent_count > 0 else None,
                "away_other_rate": interval_away_other_count / interval_acting_agent_count if interval_acting_agent_count > 0 else None,
                "random_move_rate": interval_random_move_count / interval_acting_agent_count if interval_acting_agent_count > 0 else None,
                "altruist_close_feed_rate": interval_alt_close_feed_count / interval_alt_acting_count if interval_alt_acting_count > 0 else None,
                "altruist_close_other_rate": interval_alt_close_other_count / interval_alt_acting_count if interval_alt_acting_count > 0 else None,
                "altruist_away_feed_rate": interval_alt_away_feed_count / interval_alt_acting_count if interval_alt_acting_count > 0 else None,
                "altruist_away_other_rate": interval_alt_away_other_count / interval_alt_acting_count if interval_alt_acting_count > 0 else None,
                "altruist_random_move_rate": interval_alt_random_move_count / interval_alt_acting_count if interval_alt_acting_count > 0 else None,
                "non_altruist_close_feed_rate": interval_non_alt_close_feed_count / interval_non_alt_acting_count if interval_non_alt_acting_count > 0 else None,
                "non_altruist_close_other_rate": interval_non_alt_close_other_count / interval_non_alt_acting_count if interval_non_alt_acting_count > 0 else None,
                "non_altruist_away_feed_rate": interval_non_alt_away_feed_count / interval_non_alt_acting_count if interval_non_alt_acting_count > 0 else None,
                "non_altruist_away_other_rate": interval_non_alt_away_other_count / interval_non_alt_acting_count if interval_non_alt_acting_count > 0 else None,
                "non_altruist_random_move_rate": interval_non_alt_random_move_count / interval_non_alt_acting_count if interval_non_alt_acting_count > 0 else None,
            })

    for step in range(1, total_steps + 1):
        alt_death_ages, non_alt_death_ages = field.step()

        if record_time_series:
            interval_neighbor_count += field.neighbor_agents
            interval_alt_neighbor_count += field.altruist_neighbor_agents
            interval_altruism_count += field.altruism_count
            interval_acting_agent_count += field.acting_agents

            interval_close_feed_count += field.close_feed_count
            interval_close_other_count += field.close_other_count
            interval_away_feed_count += field.away_feed_count
            interval_away_other_count += field.away_other_count
            interval_random_move_count += field.random_move_count

            interval_alt_acting_count += field.altruist_acting_agents
            interval_alt_close_feed_count += field.altruist_close_feed_count
            interval_alt_close_other_count += field.altruist_close_other_count
            interval_alt_away_feed_count += field.altruist_away_feed_count
            interval_alt_away_other_count += field.altruist_away_other_count
            interval_alt_random_move_count += field.altruist_random_move_count

            interval_non_alt_acting_count += field.non_altruist_acting_agents
            interval_non_alt_close_feed_count += field.non_altruist_close_feed_count
            interval_non_alt_close_other_count += field.non_altruist_close_other_count
            interval_non_alt_away_feed_count += field.non_altruist_away_feed_count
            interval_non_alt_away_other_count += field.non_altruist_away_other_count
            interval_non_alt_random_move_count += field.non_altruist_random_move_count

            if step % 5000 == 0:
                record_sample(step)
                interval_neighbor_count = 0
                interval_alt_neighbor_count = 0
                interval_altruism_count = 0
                interval_acting_agent_count = 0

                interval_close_feed_count = 0
                interval_close_other_count = 0
                interval_away_feed_count = 0
                interval_away_other_count = 0
                interval_random_move_count = 0

                interval_alt_acting_count = 0
                interval_alt_close_feed_count = 0
                interval_alt_close_other_count = 0
                interval_alt_away_feed_count = 0
                interval_alt_away_other_count = 0
                interval_alt_random_move_count = 0

                interval_non_alt_acting_count = 0
                interval_non_alt_close_feed_count = 0
                interval_non_alt_close_other_count = 0
                interval_non_alt_away_feed_count = 0
                interval_non_alt_away_other_count = 0
                interval_non_alt_random_move_count = 0

        if step >= eval_start_step:
            for age in alt_death_ages:
                alt_death_count += 1
                alt_death_age_sum += age
                alt_death_age_squared_sum += age * age
            for age in non_alt_death_ages:
                non_alt_death_count += 1
                non_alt_death_age_sum += age
                non_alt_death_age_squared_sum += age * age

            population = len(field.agents)
            alt_pop = field.altruist_population
            non_alt_pop = field.non_altruist_population

            population_sum += population
            population_squared_sum += population**2

            alt_pop_sum += alt_pop
            alt_pop_squared_sum += alt_pop**2

            non_alt_pop_sum += non_alt_pop
            non_alt_pop_squared_sum += non_alt_pop**2

            if population > 0:
                ratio = alt_pop / population
                alt_ratio_sum += ratio
                alt_ratio_squared_sum += ratio**2

            # 全体行動割合
            close_feed_rate_sum += field.close_feed_rate
            close_feed_rate_squared_sum += field.close_feed_rate**2
            close_other_rate_sum += field.close_other_rate
            close_other_rate_squared_sum += field.close_other_rate**2
            away_feed_rate_sum += field.away_feed_rate
            away_feed_rate_squared_sum += field.away_feed_rate**2
            away_other_rate_sum += field.away_other_rate
            away_other_rate_squared_sum += field.away_other_rate**2
            random_move_rate_sum += field.random_move_rate
            random_move_rate_squared_sum += field.random_move_rate**2

            # 利他集団行動割合（生存ステップのみ集計）
            if field.altruist_acting_agents > 0:
                alt_active_steps += 1
                alt_close_feed_rate_sum += field.altruist_close_feed_rate
                alt_close_feed_rate_squared_sum += field.altruist_close_feed_rate**2
                alt_close_other_rate_sum += field.altruist_close_other_rate
                alt_close_other_rate_squared_sum += field.altruist_close_other_rate**2
                alt_away_feed_rate_sum += field.altruist_away_feed_rate
                alt_away_feed_rate_squared_sum += field.altruist_away_feed_rate**2
                alt_away_other_rate_sum += field.altruist_away_other_rate
                alt_away_other_rate_squared_sum += field.altruist_away_other_rate**2
                alt_random_move_rate_sum += field.altruist_random_move_rate
                alt_random_move_rate_squared_sum += field.altruist_random_move_rate**2

            # 非利他集団行動割合（生存ステップのみ集計）
            if field.non_altruist_acting_agents > 0:
                non_alt_active_steps += 1
                non_alt_close_feed_rate_sum += field.non_altruist_close_feed_rate
                non_alt_close_feed_rate_squared_sum += field.non_altruist_close_feed_rate**2
                non_alt_close_other_rate_sum += field.non_altruist_close_other_rate
                non_alt_close_other_rate_squared_sum += field.non_altruist_close_other_rate**2
                non_alt_away_feed_rate_sum += field.non_altruist_away_feed_rate
                non_alt_away_feed_rate_squared_sum += field.non_altruist_away_feed_rate**2
                non_alt_away_other_rate_sum += field.non_altruist_away_other_rate
                non_alt_away_other_rate_squared_sum += field.non_altruist_away_other_rate**2
                non_alt_random_move_rate_sum += field.non_altruist_random_move_rate
                non_alt_random_move_rate_squared_sum += field.non_altruist_random_move_rate**2

            if field.neighbor_agents > 0:
                step_altruism_rate = field.altruism_count / field.neighbor_agents
                altruism_rate_sum += step_altruism_rate
                altruism_rate_squared_sum += step_altruism_rate**2
                neighbor_steps += 1

            if field.altruist_neighbor_agents > 0:
                step_alt_group_rate = field.altruism_count / field.altruist_neighbor_agents
                altruist_group_altruism_rate_sum += step_alt_group_rate
                altruist_group_altruism_rate_squared_sum += step_alt_group_rate**2
                altruist_neighbor_steps += 1

        if not field.agents:
            break

    evaluation_steps = total_steps - eval_start_step + 1
    survived = bool(field.agents)

    avg_population, std_population = mean_and_std(population_sum, population_squared_sum, evaluation_steps)
    avg_alt_pop, std_alt_pop = mean_and_std(alt_pop_sum, alt_pop_squared_sum, evaluation_steps)
    avg_non_alt_pop, std_non_alt_pop = mean_and_std(non_alt_pop_sum, non_alt_pop_squared_sum, evaluation_steps)
    avg_alt_ratio, std_alt_ratio = mean_and_std(alt_ratio_sum, alt_ratio_squared_sum, evaluation_steps)

    avg_altruism_rate, std_altruism_rate = mean_and_std(altruism_rate_sum, altruism_rate_squared_sum, neighbor_steps)
    avg_alt_group_altruism_rate, std_alt_group_altruism_rate = mean_and_std(
        altruist_group_altruism_rate_sum, altruist_group_altruism_rate_squared_sum, altruist_neighbor_steps
    )

    avg_close_feed_rate, std_close_feed_rate = mean_and_std(close_feed_rate_sum, close_feed_rate_squared_sum, evaluation_steps)
    avg_away_feed_rate, std_away_feed_rate = mean_and_std(away_feed_rate_sum, away_feed_rate_squared_sum, evaluation_steps)
    avg_away_other_rate, std_away_other_rate = mean_and_std(away_other_rate_sum, away_other_rate_squared_sum, evaluation_steps)
    avg_close_other_rate, std_close_other_rate = mean_and_std(close_other_rate_sum, close_other_rate_squared_sum, evaluation_steps)
    avg_random_move_rate, std_random_move_rate = mean_and_std(random_move_rate_sum, random_move_rate_squared_sum, evaluation_steps)

    avg_alt_close_feed_rate, std_alt_close_feed_rate = mean_and_std(alt_close_feed_rate_sum, alt_close_feed_rate_squared_sum, alt_active_steps)
    avg_alt_away_feed_rate, std_alt_away_feed_rate = mean_and_std(alt_away_feed_rate_sum, alt_away_feed_rate_squared_sum, alt_active_steps)
    avg_alt_away_other_rate, std_alt_away_other_rate = mean_and_std(alt_away_other_rate_sum, alt_away_other_rate_squared_sum, alt_active_steps)
    avg_alt_close_other_rate, std_alt_close_other_rate = mean_and_std(alt_close_other_rate_sum, alt_close_other_rate_squared_sum, alt_active_steps)
    avg_alt_random_move_rate, std_alt_random_move_rate = mean_and_std(alt_random_move_rate_sum, alt_random_move_rate_squared_sum, alt_active_steps)

    avg_non_alt_close_feed_rate, std_non_alt_close_feed_rate = mean_and_std(non_alt_close_feed_rate_sum, non_alt_close_feed_rate_squared_sum, non_alt_active_steps)
    avg_non_alt_away_feed_rate, std_non_alt_away_feed_rate = mean_and_std(non_alt_away_feed_rate_sum, non_alt_away_feed_rate_squared_sum, non_alt_active_steps)
    avg_non_alt_away_other_rate, std_non_alt_away_other_rate = mean_and_std(non_alt_away_other_rate_sum, non_alt_away_other_rate_squared_sum, non_alt_active_steps)
    avg_non_alt_close_other_rate, std_non_alt_close_other_rate = mean_and_std(non_alt_close_other_rate_sum, non_alt_close_other_rate_squared_sum, non_alt_active_steps)
    avg_non_alt_random_move_rate, std_non_alt_random_move_rate = mean_and_std(non_alt_random_move_rate_sum, non_alt_random_move_rate_squared_sum, non_alt_active_steps)

    total_death_count = alt_death_count + non_alt_death_count
    avg_death_age, std_death_age = mean_and_std(
        alt_death_age_sum + non_alt_death_age_sum,
        alt_death_age_squared_sum + non_alt_death_age_squared_sum,
        total_death_count,
    )
    avg_alt_death_age, std_alt_death_age = mean_and_std(alt_death_age_sum, alt_death_age_squared_sum, alt_death_count)
    avg_non_alt_death_age, std_non_alt_death_age = mean_and_std(non_alt_death_age_sum, non_alt_death_age_squared_sum, non_alt_death_count)

    final_alt_pop = field.altruist_population
    final_non_alt_pop = field.non_altruist_population

    result = {
        "run_id": run_id,
        "seed": seed,
        "is_extinct": not survived,
        "is_altruist_extinct": final_alt_pop == 0,
        "is_non_altruist_extinct": final_non_alt_pop == 0,
        "final_altruist_population": final_alt_pop,
        "final_non_altruist_population": final_non_alt_pop,

        "avg_population": avg_population if survived else np.nan,
        "std_population": std_population if survived else np.nan,
        "avg_altruist_population": avg_alt_pop if survived else np.nan,
        "std_altruist_population": std_alt_pop if survived else np.nan,
        "avg_non_altruist_population": avg_non_alt_pop if survived else np.nan,
        "std_non_altruist_population": std_non_alt_pop if survived else np.nan,
        "avg_altruist_ratio": avg_alt_ratio if survived else np.nan,
        "std_altruist_ratio": std_alt_ratio if survived else np.nan,

        "avg_altruism_rate": avg_altruism_rate if survived else np.nan,
        "std_altruism_rate": std_altruism_rate if survived else np.nan,
        "avg_altruist_group_altruism_rate": avg_alt_group_altruism_rate if survived else np.nan,
        "std_altruist_group_altruism_rate": std_alt_group_altruism_rate if survived else np.nan,

        "avg_death_age": avg_death_age if survived else np.nan,
        "std_death_age": std_death_age if survived else np.nan,
        "avg_altruist_death_age": avg_alt_death_age if survived else np.nan,
        "std_altruist_death_age": std_alt_death_age if survived else np.nan,
        "avg_non_altruist_death_age": avg_non_alt_death_age if survived else np.nan,
        "std_non_altruist_death_age": std_non_alt_death_age if survived else np.nan,

        "avg_close_feed_rate": avg_close_feed_rate if survived else np.nan,
        "std_close_feed_rate": std_close_feed_rate if survived else np.nan,
        "avg_away_feed_rate": avg_away_feed_rate if survived else np.nan,
        "std_away_feed_rate": std_away_feed_rate if survived else np.nan,
        "avg_away_other_rate": avg_away_other_rate if survived else np.nan,
        "std_away_other_rate": std_away_other_rate if survived else np.nan,
        "avg_close_other_rate": avg_close_other_rate if survived else np.nan,
        "std_close_other_rate": std_close_other_rate if survived else np.nan,
        "avg_random_move_rate": avg_random_move_rate if survived else np.nan,
        "std_random_move_rate": std_random_move_rate if survived else np.nan,

        "avg_altruist_close_feed_rate": avg_alt_close_feed_rate if survived else np.nan,
        "std_altruist_close_feed_rate": std_alt_close_feed_rate if survived else np.nan,
        "avg_altruist_away_feed_rate": avg_alt_away_feed_rate if survived else np.nan,
        "std_altruist_away_feed_rate": std_alt_away_feed_rate if survived else np.nan,
        "avg_altruist_away_other_rate": avg_alt_away_other_rate if survived else np.nan,
        "std_altruist_away_other_rate": std_alt_away_other_rate if survived else np.nan,
        "avg_altruist_close_other_rate": avg_alt_close_other_rate if survived else np.nan,
        "std_altruist_close_other_rate": std_alt_close_other_rate if survived else np.nan,
        "avg_altruist_random_move_rate": avg_alt_random_move_rate if survived else np.nan,
        "std_altruist_random_move_rate": std_alt_random_move_rate if survived else np.nan,

        "avg_non_altruist_close_feed_rate": avg_non_alt_close_feed_rate if survived else np.nan,
        "std_non_altruist_close_feed_rate": std_non_alt_close_feed_rate if survived else np.nan,
        "avg_non_altruist_away_feed_rate": avg_non_alt_away_feed_rate if survived else np.nan,
        "std_non_altruist_away_feed_rate": std_non_alt_away_feed_rate if survived else np.nan,
        "avg_non_altruist_away_other_rate": avg_non_alt_away_other_rate if survived else np.nan,
        "std_non_altruist_away_other_rate": std_non_alt_away_other_rate if survived else np.nan,
        "avg_non_altruist_close_other_rate": avg_non_alt_close_other_rate if survived else np.nan,
        "std_non_altruist_close_other_rate": std_non_alt_close_other_rate if survived else np.nan,
        "avg_non_altruist_random_move_rate": avg_non_alt_random_move_rate if survived else np.nan,
        "std_non_altruist_random_move_rate": std_non_alt_random_move_rate if survived else np.nan,
    }
    result.update(param_combination)
    return result


def summarize_runs(records, grid_param_keys):
    groups = (records.groupby(grid_param_keys, as_index=False) if grid_param_keys
              else records.groupby(lambda _: 0))

    survived_records = records[~records["is_extinct"]]

    total_runs_summary = groups.agg(
        total_runs=("run_id", "count"),
        altruist_extinct_runs=("is_altruist_extinct", "sum"),
        non_altruist_extinct_runs=("is_non_altruist_extinct", "sum"),
    )

    agg_spec = dict(
        survived_runs=("run_id", "count"),
        avg_population=("avg_population", "mean"),
        std_population=("avg_population", "std"),

        avg_altruist_population=("avg_altruist_population", "mean"),
        std_altruist_population=("avg_altruist_population", "std"),

        avg_non_altruist_population=("avg_non_altruist_population", "mean"),
        std_non_altruist_population=("avg_non_altruist_population", "std"),

        avg_altruist_ratio=("avg_altruist_ratio", "mean"),
        std_altruist_ratio=("avg_altruist_ratio", "std"),

        avg_altruism_rate=("avg_altruism_rate", "mean"),
        std_altruism_rate=("avg_altruism_rate", "std"),

        avg_altruist_group_altruism_rate=("avg_altruist_group_altruism_rate", "mean"),
        std_altruist_group_altruism_rate=("avg_altruist_group_altruism_rate", "std"),

        avg_death_age=("avg_death_age", "mean"),
        std_death_age=("avg_death_age", "std"),

        avg_altruist_death_age=("avg_altruist_death_age", "mean"),
        std_altruist_death_age=("avg_altruist_death_age", "std"),

        avg_non_altruist_death_age=("avg_non_altruist_death_age", "mean"),
        std_non_altruist_death_age=("avg_non_altruist_death_age", "std"),

        avg_close_feed_rate=("avg_close_feed_rate", "mean"),
        std_close_feed_rate=("avg_close_feed_rate", "std"),
        avg_away_feed_rate=("avg_away_feed_rate", "mean"),
        std_away_feed_rate=("avg_away_feed_rate", "std"),
        avg_away_other_rate=("avg_away_other_rate", "mean"),
        std_away_other_rate=("avg_away_other_rate", "std"),
        avg_close_other_rate=("avg_close_other_rate", "mean"),
        std_close_other_rate=("avg_close_other_rate", "std"),
        avg_random_move_rate=("avg_random_move_rate", "mean"),
        std_random_move_rate=("avg_random_move_rate", "std"),

        avg_altruist_close_feed_rate=("avg_altruist_close_feed_rate", "mean"),
        std_altruist_close_feed_rate=("avg_altruist_close_feed_rate", "std"),
        avg_altruist_away_feed_rate=("avg_altruist_away_feed_rate", "mean"),
        std_altruist_away_feed_rate=("avg_altruist_away_feed_rate", "std"),
        avg_altruist_away_other_rate=("avg_altruist_away_other_rate", "mean"),
        std_altruist_away_other_rate=("avg_altruist_away_other_rate", "std"),
        avg_altruist_close_other_rate=("avg_altruist_close_other_rate", "mean"),
        std_altruist_close_other_rate=("avg_altruist_close_other_rate", "std"),
        avg_altruist_random_move_rate=("avg_altruist_random_move_rate", "mean"),
        std_altruist_random_move_rate=("avg_altruist_random_move_rate", "std"),

        avg_non_altruist_close_feed_rate=("avg_non_altruist_close_feed_rate", "mean"),
        std_non_altruist_close_feed_rate=("avg_non_altruist_close_feed_rate", "std"),
        avg_non_altruist_away_feed_rate=("avg_non_altruist_away_feed_rate", "mean"),
        std_non_altruist_away_feed_rate=("avg_non_altruist_away_feed_rate", "std"),
        avg_non_altruist_away_other_rate=("avg_non_altruist_away_other_rate", "mean"),
        std_non_altruist_away_other_rate=("avg_non_altruist_away_other_rate", "std"),
        avg_non_altruist_close_other_rate=("avg_non_altruist_close_other_rate", "mean"),
        std_non_altruist_close_other_rate=("avg_non_altruist_close_other_rate", "std"),
        avg_non_altruist_random_move_rate=("avg_non_altruist_random_move_rate", "mean"),
        std_non_altruist_random_move_rate=("avg_non_altruist_random_move_rate", "std"),
    )

    within_run_std_cols = [
        "std_population",
        "std_altruist_population",
        "std_non_altruist_population",
        "std_altruist_ratio",
        "std_altruism_rate",
        "std_death_age",
        "std_altruist_death_age",
        "std_non_altruist_death_age",
        "std_close_feed_rate",
        "std_away_feed_rate",
        "std_away_other_rate",
        "std_close_other_rate",
        "std_random_move_rate",
    ]

    if survived_records.empty:
        summary = total_runs_summary.copy()
        for col in agg_spec:
            summary[col] = np.nan
        for col in within_run_std_cols:
            summary[f"avg_within_run_{col}"] = np.nan
    else:
        survived_groups = (
            survived_records.groupby(grid_param_keys, as_index=False)
            if grid_param_keys
            else survived_records.groupby(lambda _: 0)
        )
        survived_summary = survived_groups.agg(**agg_spec)
        within_std_summary = (
            survived_groups[within_run_std_cols]
            .mean()
            .rename(columns={c: f"avg_within_run_{c}" for c in within_run_std_cols})
        )
        if grid_param_keys:
            survived_summary = pd.merge(survived_summary, within_std_summary, on=grid_param_keys, how="left")
            summary = pd.merge(total_runs_summary, survived_summary, on=grid_param_keys, how="left")
        else:
            survived_summary = pd.concat([survived_summary, within_std_summary], axis=1)
            summary = pd.concat([total_runs_summary, survived_summary], axis=1)

    summary["survived_runs"] = summary["survived_runs"].fillna(0).astype(int)
    summary["extinction_rate"] = 1.0 - (summary["survived_runs"] / summary["total_runs"])
    summary["altruist_extinction_rate"] = summary["altruist_extinct_runs"] / summary["total_runs"]
    summary["non_altruist_extinction_rate"] = summary["non_altruist_extinct_runs"] / summary["total_runs"]

    return summary


def run_condition(args_tuple):
    field_class, param_combination, sim_config, fixed_params = args_tuple
    num_runs = sim_config["num_runs"]
    records = []
    time_series_records = []

    for run_id in range(num_runs):
        run_started_at = time.perf_counter()
        rec = run_single_simulation(
            field_class=field_class,
            param_combination=param_combination,
            sim_config=sim_config,
            fixed_params=fixed_params,
            run_id=run_id,
            time_series_records=time_series_records,
        )
        run_elapsed_seconds = time.perf_counter() - run_started_at
        records.append(rec)

        param_str = ", ".join([f"{k}={v}" for k, v in param_combination.items()])
        print(
            f"Completed: [{param_str}], run {run_id + 1}/{num_runs}, "
            f"elapsed: {run_elapsed_seconds:.3f} s",
            flush=True,
        )

    return records, time_series_records


def _iter_condition_results(tasks, workers):
    if workers == 1:
        yield from map(run_condition, tasks)
        return
    task_iterator = iter(tasks)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        pending = {
            executor.submit(run_condition, task)
            for task in itertools.islice(task_iterator, workers)
        }
        while pending:
            done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                result = future.result()
                next_task = next(task_iterator, None)
                if next_task is not None:
                    pending.add(executor.submit(run_condition, next_task))
                yield result


def expand_grid_parameters(grid_params):
    expanded = {}
    for name, values in grid_params.items():
        if isinstance(values, dict):
            if set(values) != {"start", "stop", "step"}:
                raise ValueError(f"Range for {name} needs start, stop and step.")
            start, stop, step = (Decimal(str(values[key])) for key in ("start", "stop", "step"))
            if not all(value.is_finite() for value in (start, stop, step)) or step == 0:
                raise ValueError(f"Range for {name} must be finite with a nonzero step.")
            values = []
            current = start
            while (current < stop if step > 0 else current > stop):
                values.append(int(current) if current == current.to_integral_value() else float(current))
                current += step
        if not isinstance(values, list) or not values:
            raise ValueError(f"Grid parameter {name} must contain at least one value.")
        expanded[name] = values
    keys = list(expanded)
    return [dict(zip(keys, values)) for values in itertools.product(*expanded.values())]


def run_experiment(config, data_dir=None):
    experiment_started_at = time.perf_counter()
    exp_name = config.get("experiment_name", "default_exp")
    if not isinstance(exp_name, str) or not exp_name or exp_name in {".", ".."} or "/" in exp_name or "\\" in exp_name:
        raise ValueError("experiment_name must be a directory name.")
    sim_config = {"workers": 1, "num_runs": 1, "base_seed": 42, **config["simulation"]}
    grid_params = config["grid_parameters"]
    fixed_params = config.get("fixed_field_parameters", {})
    workers = sim_config["workers"]
    num_runs = sim_config["num_runs"]
    eval_start_step = sim_config["eval_start_step"]
    total_steps = sim_config["total_steps"]
    if any(type(value) is not int for value in (workers, num_runs, total_steps, eval_start_step)) or workers <= 0 or num_runs <= 0 or not 1 <= eval_start_step <= total_steps:
        raise ValueError("Workers/runs must be positive integers and the evaluation window must be valid.")

    field_class = get_field_class(config["field_class"])
    agent_class = get_agent_class(config["agent_class"])
    if (field_class.__name__, agent_class.__name__) not in [("FieldMix", "AgentMix")]:
        raise ValueError("simu_every_para_up_mix requires FieldMix and AgentMix.")
    if agent_class.__name__.removeprefix("Agent") != field_class.__name__.removeprefix("Field"):
        raise ValueError("agent_class and field_class must use the same version.")
    combinations = expand_grid_parameters(grid_params)
    for combination in combinations:
        inspect.signature(field_class).bind(**{**fixed_params, **combination})

    exp_data_dir = Path(DATA_DIR if data_dir is None else data_dir) / exp_name
    exp_data_dir.mkdir(parents=True, exist_ok=True)

    with open(exp_data_dir / "config_used.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    raw_path = exp_data_dir / "raw_data.csv"
    summary_path = exp_data_dir / "summary_data.csv"
    time_series_path = exp_data_dir / "time_series_data.csv"

    grid_keys = list(grid_params.keys())

    print(f"--- Experiment: {exp_name} ---")
    print(f"Target Field Class: {config['field_class']}")
    print(
        f"Starting {len(combinations)} conditions x {num_runs} runs with {workers} workers..."
    )

    tasks = [
        (field_class, combo, sim_config, fixed_params) for combo in combinations
    ]

    all_raw_records = []
    time_series_fieldnames = [
        *grid_keys,
        "run_id",
        "seed",
        "step",
        "population",
        "altruist_population",
        "non_altruist_population",
        "altruist_ratio",
        "altruism_rate",
        "altruist_group_altruism_rate",
        "close_feed_rate",
        "close_other_rate",
        "away_feed_rate",
        "away_other_rate",
        "random_move_rate",
        "altruist_close_feed_rate",
        "altruist_close_other_rate",
        "altruist_away_feed_rate",
        "altruist_away_other_rate",
        "altruist_random_move_rate",
        "non_altruist_close_feed_rate",
        "non_altruist_close_other_rate",
        "non_altruist_away_feed_rate",
        "non_altruist_away_other_rate",
        "non_altruist_random_move_rate",
    ]
    with time_series_path.open("w", newline="", encoding="utf-8") as series_file:
        series_writer = csv.DictWriter(series_file, fieldnames=time_series_fieldnames)
        series_writer.writeheader()
        for records, time_series_records in _iter_condition_results(tasks, workers):
            all_raw_records.extend(records)
            series_writer.writerows(time_series_records)

    raw_df = pd.DataFrame(all_raw_records)
    raw_df.to_csv(raw_path, index=False)
    summary_df = summarize_runs(raw_df, grid_keys)
    summary_df.to_csv(summary_path, index=False)
    experiment_elapsed_seconds = time.perf_counter() - experiment_started_at

    print(f"\nSimulation Complete!")
    print(f"Total elapsed time: {experiment_elapsed_seconds:.3f} s")
    print(f"Raw data saved to: {raw_path}")
    print(f"Summary data saved to: {summary_path}")
    print(f"Time series data saved to: {time_series_path}")

    return raw_df, summary_df


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a simulation experiment from JSON config.")
    parser.add_argument("--config", required=True, help="Path to an experiment JSON file")
    args = parser.parse_args(argv)
    with Path(args.config).open(encoding="utf-8") as file:
        config = json.load(file)
    run_experiment(config)


if __name__ == "__main__":
    main()