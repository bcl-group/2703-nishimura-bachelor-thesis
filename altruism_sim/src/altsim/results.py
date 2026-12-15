"""保存した結果の読み込み（notebook から使う）。

    from altsim.results import load_results
    r = load_results("evolving_altruism_death_threshold")  # その実験の最新の結果
    r.summary, r.runs, r.timeseries, r.config, r.meta
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from .runner import RESULTS_DIR


@dataclass
class Results:
    path: Path
    config: dict
    meta: dict
    runs: pd.DataFrame
    summary: pd.DataFrame
    timeseries: pd.DataFrame | None
    genotypes: pd.DataFrame | None

    @property
    def sweep_keys(self) -> list[str]:
        return list((self.config.get("sweep") or {}).keys())


def find_result_dir(name_or_path: str | Path, which: str = "latest") -> Path:
    p = Path(name_or_path)
    if (p / "runs.csv").exists():
        return p
    exp_dir = RESULTS_DIR / str(name_or_path)
    runs = sorted(d for d in exp_dir.iterdir() if (d / "runs.csv").exists()) if exp_dir.exists() else []
    if not runs:
        raise FileNotFoundError(f"no results for '{name_or_path}' under {RESULTS_DIR}")
    if which == "latest":
        return runs[-1]
    return exp_dir / which


def load_results(name_or_path: str | Path, which: str = "latest") -> Results:
    d = find_result_dir(name_or_path, which)

    def opt(name):
        f = d / name
        return pd.read_csv(f) if f.exists() else None

    return Results(
        path=d,
        config=yaml.safe_load((d / "config_resolved.yaml").read_text(encoding="utf-8")),
        meta=json.loads((d / "meta.json").read_text()),
        runs=pd.read_csv(d / "runs.csv"),
        summary=pd.read_csv(d / "summary.csv"),
        timeseries=opt("timeseries.csv"),
        genotypes=opt("genotypes.csv"),
    )


def list_results() -> pd.DataFrame:
    rows = []
    for meta_file in sorted(RESULTS_DIR.glob("*/*/meta.json")):
        m = json.loads(meta_file.read_text())
        rows.append({"experiment": meta_file.parent.parent.name, "run": meta_file.parent.name,
                     "model": m.get("model"), "seconds": m.get("seconds"), "git_commit": (m.get("git_commit") or "")[:8]})
    return pd.DataFrame(rows)
