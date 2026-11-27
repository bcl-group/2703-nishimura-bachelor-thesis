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

    population_sum = 0
    population_squared_sum = 0
    # ★削除: 未使用だった altruism_sum, *_count_sum 変数を削除
    altruism_rate_sum = 0
    altruism_rate_squared_sum = 0
    neighbor_steps = 0

    close_feed_rate_sum = 0
    close_feed_rate_squared_sum = 0
    close_other_rate_sum = 0
    close_other_rate_squared_sum = 0
    away_feed_rate_sum = 0
    away_feed_rate_squared_sum = 0
    away_other_rate_sum = 0
    away_other_rate_squared_sum = 0
    random_move_rate_sum = 0
    random_move_rate_squared_sum = 0

    record_time_series = time_series_records is not None

    # 5000ステップ区間の割合計算用に、区間内のカウントは保持する
    interval_neighbor_count = 0
    interval_altruism_count = 0
    interval_acting_agent_count = 0

    interval_close_feed_count = 0
    interval_close_other_count = 0
    interval_away_feed_count = 0
    interval_away_other_count = 0
    interval_random_move_count = 0

    death_count = 0
    death_age_sum = 0
    death_age_squared_sum = 0

    def record_sample(sample_step, population):
        identifiers = {
            **param_combination,
            "run_id": run_id,
            "seed": seed,
            "step": sample_step,
        }
        if record_time_series:
            # ★修正: time_series_fieldnames に合わせて *_count を削除し、割合(*_rate)のみ記録
            time_series_records.append({
                **identifiers,
                "population": population,
                "altruism_rate": interval_altruism_count / interval_neighbor_count if interval_neighbor_count > 0 else None,
                "close_feed_rate": interval_close_feed_count / interval_acting_agent_count if interval_acting_agent_count > 0 else None,
                "close_other_rate": interval_close_other_count / interval_acting_agent_count if interval_acting_agent_count > 0 else None,
                "away_feed_rate": interval_away_feed_count / interval_acting_agent_count if interval_acting_agent_count > 0 else None,
                "away_other_rate": interval_away_other_count / interval_acting_agent_count if interval_acting_agent_count > 0 else None,
                "random_move_rate": interval_random_move_count / interval_acting_agent_count if interval_acting_agent_count > 0 else None,
            })

    for step in range(1, total_steps + 1):
        death_ages = field.step()
        if record_time_series:
            interval_neighbor_count += field.neighbor_agents
            interval_altruism_count += field.altruism_count
            interval_acting_agent_count += field.acting_agents

            interval_close_feed_count += field.close_feed_count
            interval_close_other_count += field.close_other_count
            interval_away_feed_count += field.away_feed_count
            interval_away_other_count += field.away_other_count
            interval_random_move_count += field.random_move_count
            if step % 5000 == 0:
                record_sample(step, len(field.agents))
                interval_neighbor_count = 0
                interval_altruism_count = 0
                interval_acting_agent_count = 0

                interval_close_feed_count = 0
                interval_close_other_count = 0
                interval_away_feed_count = 0
                interval_away_other_count = 0
                interval_random_move_count = 0

        if step >= eval_start_step:
            for age in death_ages:
                death_count += 1
                death_age_sum += age
                death_age_squared_sum += age * age
            population = len(field.agents)
            population_sum += population
            population_squared_sum += population**2

            # ★削除: 未使用の *_count_sum への加算を削除し、割合のみ集計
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

            if field.neighbor_agents > 0:
                            step_altruism_rate = field.altruism_count / field.neighbor_agents
                            altruism_rate_sum += step_altruism_rate
                            altruism_rate_squared_sum += step_altruism_rate**2
                            neighbor_steps += 1

        if not field.agents:
            break

    evaluation_steps = total_steps - eval_start_step + 1
    avg_population, std_population = mean_and_std(
        population_sum, population_squared_sum, evaluation_steps
    )
    avg_altruism_rate, std_altruism_rate = mean_and_std(
        altruism_rate_sum, altruism_rate_squared_sum, neighbor_steps
    )
    avg_close_feed_rate, std_close_feed_rate = mean_and_std(
        close_feed_rate_sum, close_feed_rate_squared_sum, evaluation_steps
    )
    avg_away_feed_rate, std_away_feed_rate = mean_and_std(
        away_feed_rate_sum, away_feed_rate_squared_sum, evaluation_steps
    )
    avg_away_other_rate, std_away_other_rate = mean_and_std(
        away_other_rate_sum, away_other_rate_squared_sum, evaluation_steps
    )
    avg_close_other_rate, std_close_other_rate = mean_and_std(
        close_other_rate_sum, close_other_rate_squared_sum, evaluation_steps
    )
    avg_random_move_rate, std_random_move_rate = mean_and_std(
        random_move_rate_sum, random_move_rate_squared_sum, evaluation_steps
    )

    avg_death_age, std_death_age = mean_and_std(
        death_age_sum, death_age_squared_sum, death_count
    )

    result = {
        "run_id": run_id,
        "seed": seed,
        "is_extinct": not field.agents,  # エージェントが0で終了（絶滅）したか
        "avg_population": avg_population if field.agents else np.nan,
        "std_population": std_population if field.agents else np.nan,
        "avg_altruism_rate": avg_altruism_rate if field.agents else np.nan,
        "std_altruism_rate": std_altruism_rate if field.agents else np.nan,
        "avg_death_age": avg_death_age if field.agents else np.nan,
        "std_death_age": std_death_age if field.agents else np.nan,
        "avg_close_feed_rate": avg_close_feed_rate if field.agents else np.nan,
        "std_close_feed_rate": std_close_feed_rate if field.agents else np.nan,
        "avg_away_feed_rate": avg_away_feed_rate if field.agents else np.nan,
        "std_away_feed_rate": std_away_feed_rate if field.agents else np.nan,
        "avg_away_other_rate": avg_away_other_rate if field.agents else np.nan,
        "std_away_other_rate": std_away_other_rate if field.agents else np.nan,
        "avg_close_other_rate": avg_close_other_rate if field.agents else np.nan,
        "std_close_other_rate": std_close_other_rate if field.agents else np.nan,
        "avg_random_move_rate": avg_random_move_rate if field.agents else np.nan,
        "std_random_move_rate": std_random_move_rate if field.agents else np.nan,
    }
    result.update(param_combination)
    return result


def summarize_runs(records, grid_param_keys):
    groups = (records.groupby(grid_param_keys, as_index=False) if grid_param_keys
              else records.groupby(lambda _: 0))

    # 生存した run のみを抽出したグループ
    survived_records = records[~records["is_extinct"]]
    survived_groups = (survived_records.groupby(grid_param_keys, as_index=False) if grid_param_keys
                       else survived_records.groupby(lambda _: 0))

    # 全体の試行数と生存試行数を集計
    total_runs_summary = groups.agg(total_runs=("run_id", "count"))
    survived_summary = survived_groups.agg(
        survived_runs=("run_id", "count"),
        avg_population=("avg_population", "mean"),
        std_population=("avg_population", "std"),
        avg_within_run_std_population=("std_population", "mean"),
        avg_altruism_rate=("avg_altruism_rate", "mean"),
        std_altruism_rate=("avg_altruism_rate", "std"),
        avg_within_run_std_altruism_rate=("std_altruism_rate", "mean"),
        avg_death_age=("avg_death_age", "mean"),
        std_death_age=("avg_death_age", "std"),
        avg_within_run_std_death_age=("std_death_age", "mean"),
        avg_close_feed_rate=("avg_close_feed_rate", "mean"),
        std_close_feed_rate=("avg_close_feed_rate", "std"),
        avg_within_run_std_close_feed_rate=("std_close_feed_rate", "mean"),
        avg_away_feed_rate=("avg_away_feed_rate", "mean"),
        std_away_feed_rate=("avg_away_feed_rate", "std"),
        avg_within_run_std_away_feed_rate=("std_away_feed_rate", "mean"),
        avg_away_other_rate=("avg_away_other_rate", "mean"),
        std_away_other_rate=("avg_away_other_rate", "std"),
        avg_within_run_std_away_other_rate=("std_away_other_rate", "mean"),
        avg_close_other_rate=("avg_close_other_rate", "mean"),
        std_close_other_rate=("avg_close_other_rate", "std"),
        avg_within_run_std_close_other_rate=("std_close_other_rate", "mean"),
        avg_random_move_rate=("avg_random_move_rate", "mean"),
        std_random_move_rate=("avg_random_move_rate", "std"),
        avg_within_run_std_random_move_rate=("std_random_move_rate", "mean"),
    )

    # 結合して絶滅率（extinction_rate）を算出
    summary = pd.merge(total_runs_summary, survived_summary, on=grid_param_keys, how="left")
    summary["survived_runs"] = summary["survived_runs"].fillna(0).astype(int)
    summary["extinction_rate"] = 1.0 - (summary["survived_runs"] / summary["total_runs"])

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
    if (field_class.__name__, agent_class.__name__) not in [("FieldV1_1", "AgentV1_1")]:
        raise ValueError("simu_every_para_up_v1_1 requires FieldV1_1 and AgentV1_1.")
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
        "altruism_rate",
        "close_feed_rate",
        "close_other_rate",
        "away_feed_rate",
        "away_other_rate",
        "random_move_rate",
    ]
    with time_series_path.open("w", newline="", encoding="utf-8") as series_file:
        series_writer = csv.DictWriter(series_file, fieldnames=time_series_fieldnames)
        series_writer.writeheader()
        for records, time_series_records in _iter_condition_results(tasks, workers):
            all_raw_records.extend(records)
            series_writer.writerows(time_series_records)

    raw_df = pd.DataFrame(all_raw_records)
    summary_df = summarize_runs(raw_df, grid_keys)
    raw_df.to_csv(raw_path, index=False)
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