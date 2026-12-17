"""解析スクリプト共通の部品（analysis/*.py から import common で使う）。"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from altsim.results import Results, load_results  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent / "figures"
DT = "energy.death_threshold"
SPLIT = -5.0           # これ以下を「粗い刻み」、これ以上を「細かい刻み」のパネルに描く（-5 は両方に入れる）

STYLE = {               # ラベル -> 線の書式
    "no_altruism": dict(color="tab:blue", marker="o"),
    "all_altruists": dict(color="tab:red", marker="s"),
    "mixed 3:7": dict(color="tab:green", marker="^", ls="--"),
    "mixed 5:5": dict(color="tab:olive", marker="^", ls="--"),
    "mixed 7:3": dict(color="tab:purple", marker="^", ls="--"),
}


ROOT: Path | None = None   # --root で結果の置き場所を変える（既定は altsim の results/）


def load_available(names: list[str]) -> dict[str, Results]:
    """結果がある実験だけ読み込む（無いものは警告して飛ばす）。各実験の最新の結果を使う。"""
    out = {}
    for name in names:
        try:
            if ROOT is None:
                out[name] = load_results(name)
            else:
                cands = sorted(d for d in (ROOT / name).glob("*") if (d / "runs.csv").exists())
                if not cands:
                    raise FileNotFoundError(name)
                out[name] = load_results(cands[-1])
        except FileNotFoundError:
            print(f"[skip] no results: {name}", file=sys.stderr)
    return out


def ratio_label(k: int, n: int) -> str:
    a = round(10 * k / n)
    return f"mixed {a}:{10 - a}"


def with_labels(r: Results, df: pd.DataFrame) -> pd.DataFrame:
    """runs / summary の各行に、図の凡例に使う 'label' 列を付ける。"""
    model = r.config.get("model")
    df = df.copy()
    if model == "mixed_altruists" and "altruism.initial_altruists" in df:
        n = int(r.config["world"]["initial_agents"])
        df["label"] = [ratio_label(int(k), n) for k in df["altruism.initial_altruists"]]
    else:
        df["label"] = model
    return df


def survived(runs: pd.DataFrame) -> pd.DataFrame:
    return runs[~runs["is_extinct"].astype(bool)]


def two_panel_axes(n_rows: int, title: str, width: float = 10.0):
    """行 = 指標、列 = [死亡閾値 <= -5（粗い刻み）, -5 <= 死亡閾値（細かい刻み）]。"""
    fig, axes = plt.subplots(n_rows, 2, figsize=(width, 2.6 * n_rows), squeeze=False,
                             sharey="row", gridspec_kw={"width_ratios": [1.6, 1]})
    fig.suptitle(title)
    axes[-1, 0].set_xlabel("death threshold (<= -5)")
    axes[-1, 1].set_xlabel("death threshold (-5 .. 0)")
    return fig, axes


def plot_vs_threshold(axes_row, x, y, yerr, label):
    """死亡閾値に対する 1 本の線を、粗い刻み・細かい刻みの 2 パネルに描く。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    yerr = None if yerr is None else np.asarray(yerr, float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    yerr = None if yerr is None else yerr[order]
    style = STYLE.get(label, {})
    for ax, mask in ((axes_row[0], x <= SPLIT), (axes_row[1], x >= SPLIT)):
        if mask.any():
            ax.errorbar(x[mask], y[mask], yerr=None if yerr is None else yerr[mask],
                        label=label, capsize=2, ms=4, lw=1.2, **style)


def run_stats(runs: pd.DataFrame, metric: str, group_col: str = "label") -> pd.DataFrame:
    """死亡閾値ごと・ラベルごとの、生存した試行の平均・SD・試行数と生存率。"""
    rows = []
    for (dt, lab), g in runs.groupby([DT, group_col]):
        alive = survived(g)[metric].dropna()
        rows.append({DT: dt, group_col: lab, "n_runs": len(g), "survival_rate": 1 - g["is_extinct"].astype(bool).mean(),
                     f"{metric}": alive.mean() if len(alive) else np.nan,
                     f"{metric}_sd": alive.std(ddof=1) if len(alive) > 1 else np.nan,
                     "n_survived": len(alive)})
    return pd.DataFrame(rows)


def mann_whitney(a, b) -> tuple[float, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    res = mannwhitneyu(a, b, alternative="two-sided")
    return float(res.statistic), float(res.pvalue)
