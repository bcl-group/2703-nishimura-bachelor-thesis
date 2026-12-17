"""確認実験（thesis_conv_*_10）から、本番の総ステップ数 T を決める（2026-12-17 に決めた規則）。

規則:
  候補 T = 300k, 500k, 1M のうち、次を満たす最小のもの。
  全てのモデル × 死亡閾値で、各指標について
    |評価区間 (T-100k, T] の平均 − 直前の区間 (T-200k, T-100k] の平均|  <  試行間 SD（評価区間）× 0.5
  平均・SD は試行ごとの区間平均を、試行間でとったもの。
  指標: 人口、寿命（区間の平均人口 ÷ 1 ステップあたりの出生数）、5 種類の行動の割合（全部満たすこと）、
        重みの割合 w_*（列の 9 割以上で満たすこと）。
  SD が 0 のときは差が 1e-9 未満なら満たすとする（全試行が同じ値に固定されたとき）。
  寿命が計算できない（区間に出生が無い）試行が多く、有効な試行が 3 未満のときは「満たさない」とする。
  どの候補でも満たさない条件があれば T = 1M とし、その条件を「参考値」として一覧に出す。

出力（analysis/figures/convergence/）:
  convergence_table.csv  モデル × 閾値 × 候補 T × 指標 ごとの差・SD・判定
  convergence_summary.csv モデル × 閾値 × 候補 T ごとの判定（不合格の指標名つき）
  convergence_<指標>.png 100k 区間ごとの試行平均の推移（閾値ごとに 1 本、モデルごとに 1 列）
  decision.txt           選んだ T（1 行目）と理由
標準出力の最後の行に T を出す。

    python analysis/convergence_check.py
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import common  # noqa: F401  （matplotlib の設定）
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from altsim.results import load_results

DT = "energy.death_threshold"
CANDIDATES = [300_000, 500_000, 1_000_000]
WIN = 100_000
ACTIONS = ["rate_approach_food", "rate_approach_other", "rate_avoid_food", "rate_avoid_other", "rate_random"]
MAIN = ["population", "lifespan"] + ACTIONS
WEIGHT_PASS_SHARE = 0.9
MIN_VALID_RUNS = 3
OUT = Path(__file__).resolve().parent / "figures" / "convergence"


def window_means(ts: pd.DataFrame, a: int, b: int, wcols: list[str]) -> pd.DataFrame:
    """試行ごとの区間 (a, b] の平均。寿命 = 平均人口 / 出生数。"""
    s = ts[(ts["step"] > a) & (ts["step"] <= b)]
    g = s.groupby("run_id")
    out = g[["population", "births"] + ACTIONS + wcols].mean()
    out["lifespan"] = np.where(out["births"] > 0, out["population"] / out["births"].where(out["births"] > 0), np.nan)
    return out


def judge(prev: pd.Series, ev: pd.Series, is_lifespan: bool) -> dict:
    ok_runs = prev.notna() & ev.notna()
    n = int(ok_runs.sum())
    if n < (MIN_VALID_RUNS if is_lifespan else 2):
        return dict(diff=math.nan, sd=math.nan, n=n, ok=False)
    diff = float(ev[ok_runs].mean() - prev[ok_runs].mean())
    sd = float(ev[ok_runs].std())
    ok = abs(diff) < 0.5 * sd if sd > 0 else abs(diff) < 1e-9
    return dict(diff=diff, sd=sd, n=n, ok=bool(ok))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["no_altruism", "all_altruists"])
    ap.add_argument("--board", default="10")
    ap.add_argument("--root", type=Path, default=None, help="結果の置き場所（既定は altsim の results/）")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows, series = [], []
    for model in args.models:
        name = f"thesis_conv_{model}_{args.board}"
        if args.root is None:
            r = load_results(name)
        else:
            r = load_results(sorted(d for d in (args.root / name).glob("*") if (d / "runs.csv").exists())[-1])
        ts = r.timeseries
        total = int(r.config["simulation"]["total_steps"])
        if DT in r.runs:
            dts = r.runs.groupby("condition_id")[DT].first()
        else:
            dts = pd.Series({0: float(r.config["energy"]["death_threshold"])})
        wcols = [c for c in ts.columns if c.startswith("w_")]
        for cid, dt in dts.items():
            t = ts[ts["condition_id"] == cid]
            for a in range(0, total, WIN):
                wm = window_means(t, a, a + WIN, wcols)
                series.append({"model": model, "dt": dt, "end": a + WIN,
                               **{k: wm[k].mean() for k in MAIN}})
            for T in CANDIDATES:
                if T > total:
                    continue
                prev = window_means(t, T - 2 * WIN, T - WIN, wcols)
                ev = window_means(t, T - WIN, T, wcols)
                for k in MAIN + wcols:
                    j = judge(prev[k], ev[k], k == "lifespan")
                    rows.append({"model": model, "dt": dt, "T": T, "indicator": k,
                                 "prev_mean": prev[k].mean(), "eval_mean": ev[k].mean(), **j})

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "convergence_table.csv", index=False)

    summ = []
    for (model, dt, T), g in table.groupby(["model", "dt", "T"]):
        main = g[g["indicator"].isin(MAIN)]
        w = g[g["indicator"].str.startswith("w_")]
        failed = main.loc[~main["ok"], "indicator"].tolist()
        w_share = float(w["ok"].mean()) if len(w) else 1.0
        ok = not failed and w_share >= WEIGHT_PASS_SHARE
        summ.append({"model": model, "dt": dt, "T": T, "ok": ok, "failed_main": " ".join(failed),
                     "weights_pass_share": round(w_share, 3)})
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "convergence_summary.csv", index=False)

    chosen, reason = None, ""
    for T in CANDIDATES:
        s = summ[summ["T"] == T]
        if len(s) and s["ok"].all():
            chosen, reason = T, f"all {len(s)} model x threshold conditions pass at T={T}"
            break
    flagged = []
    if chosen is None:
        chosen = CANDIDATES[-1]
        s = summ[summ["T"] == chosen]
        flagged = s.loc[~s["ok"], ["model", "dt", "failed_main", "weights_pass_share"]].values.tolist()
        reason = f"no candidate passes everywhere; T={chosen}; reference-only conditions: {flagged}"

    # 図: 指標ごとに、モデル列 × 閾値の線
    ser = pd.DataFrame(series)
    for k in MAIN:
        fig, axes = plt.subplots(1, len(args.models), figsize=(6 * len(args.models), 4), squeeze=False, sharey=True)
        for ax, model in zip(axes[0], args.models):
            d = ser[ser["model"] == model]
            cmap = plt.get_cmap("viridis")
            dts = sorted(d["dt"].unique())
            for i, dt in enumerate(dts):
                e = d[d["dt"] == dt]
                ax.plot(e["end"] / 1e3, e[k], color=cmap(i / max(1, len(dts) - 1)), label=f"{dt:g}", lw=1.2)
            for T in CANDIDATES:
                ax.axvline(T / 1e3, color="gray", lw=0.6, ls=":")
            ax.axvline(chosen / 1e3, color="red", lw=1)
            ax.set_title(model)
            ax.set_xlabel("end of 100k window (k steps)")
            if k == "lifespan":
                ax.set_yscale("log")
        axes[0][0].set_ylabel(k)
        axes[0][-1].legend(title="death threshold", fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(OUT / f"convergence_{k}.png", dpi=120)
        plt.close(fig)

    (OUT / "decision.txt").write_text(f"{chosen}\n{reason}\n", encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summ.pivot_table(index=["model", "dt"], columns="T", values="ok").to_string())
    print(reason, file=sys.stderr)
    print(chosen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
