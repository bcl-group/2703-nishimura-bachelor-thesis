"""譲渡あり（transfer.amount=1）と中立条件（amount=0）の「譲渡の意思率」を比べる。

対象: thesis_evolving_altruism_{10,20}, thesis_evolving_altruism_partner_obs_{10,20}（それぞれ最新の結果）
出力（analysis/figures/）:
  neutral_comparison.csv          盤面 x モデル x 量 ごとの試行数・平均・中央値と、Mann-Whitney U 検定
  neutral_intent_hist.png         試行ごとの intent_rate_mean の分布（量 1 と 0 を重ねる）
  intent_timeseries.png           intent_rate の時系列（試行平均 ± SD）
  density_example_<exp>.png       最後の記録時点の人口・餌密度マップ（量 1、試行 0）

必要なパッケージ: pip install -e ".[analysis]"（matplotlib, scipy）
例: python analysis/neutral_comparison.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from altsim.results import load_maps, load_results

EXPERIMENTS = [f"thesis_{m}_{b}" for m in ("evolving_altruism", "evolving_altruism_partner_obs") for b in (10, 20)]
OUT = Path(__file__).resolve().parent / "figures"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiments", nargs="+", default=EXPERIMENTS, help="実験名または結果ディレクトリ")
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = {name: load_results(name) for name in args.experiments}
    rows = []
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3.2), squeeze=False, sharey=True)
    fig_ts, axes_ts = plt.subplots(1, len(results), figsize=(4 * len(results), 3.2), squeeze=False, sharey=True)
    bins = np.linspace(0, 1, 21)
    for k, (name, r) in enumerate(results.items()):
        runs = r.runs[~r.runs["is_extinct"].astype(bool)]
        samples = {}
        for amount, g in runs.groupby("transfer.amount"):
            x = g["intent_rate_mean"].dropna().to_numpy()
            samples[amount] = x
            rows.append({"experiment": name, "transfer.amount": amount, "survived_runs": len(x),
                         "total_runs": int((r.runs["transfer.amount"] == amount).sum()),
                         "intent_mean": x.mean() if len(x) else np.nan,
                         "intent_median": np.median(x) if len(x) else np.nan,
                         "intent_sd": x.std(ddof=1) if len(x) > 1 else np.nan})
            axes[0, k].hist(x, bins=bins, alpha=0.6, label=f"amount={amount:g} (n={len(x)})")
        if 1.0 in samples and 0.0 in samples and len(samples[1.0]) and len(samples[0.0]):
            u, pval = mannwhitneyu(samples[1.0], samples[0.0], alternative="two-sided")
            rows.append({"experiment": name, "transfer.amount": "1 vs 0", "mannwhitney_U": u, "p_value": pval})
        ax = axes[0, k]
        ax.set_title(name.replace("thesis_", ""), fontsize=9)
        ax.set_xlabel("intent_rate (eval mean per run)")
        ax.legend(fontsize=7)

        ts = r.timeseries
        if ts is not None and "intent_rate" in ts:
            for amount, g in ts.groupby("transfer.amount"):
                s = g.groupby("step")["intent_rate"].agg(["mean", "std"])
                axt = axes_ts[0, k]
                axt.plot(s.index, s["mean"], label=f"amount={amount:g}")
                axt.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], alpha=0.2)
            axes_ts[0, k].set_title(name.replace("thesis_", ""), fontsize=9)
            axes_ts[0, k].set_xlabel("step")
            axes_ts[0, k].legend(fontsize=7)

        # 密度マップの例（量 1 の条件、試行 0、最後の記録）
        cond = r.runs.loc[r.runs["transfer.amount"] == 1.0, "condition_id"]
        try:
            m = load_maps(r, int(cond.iloc[0]), 0)
        except (FileNotFoundError, IndexError):
            continue
        fm, (a1, a2) = plt.subplots(1, 2, figsize=(7, 3.2))
        for a, data, title in ((a1, m.pop_density[-1], "population density"), (a2, m.food_density[-1], "food density")):
            im = a.imshow(data, cmap="viridis")
            a.set_title(f"{title} (step {m.steps[-1]})", fontsize=9)
            fm.colorbar(im, ax=a, fraction=0.046)
        fm.tight_layout()
        fm.savefig(out / f"density_example_{name}.png", dpi=150)
        plt.close(fm)

    axes[0, 0].set_ylabel("runs")
    axes_ts[0, 0].set_ylabel("intent_rate")
    fig.tight_layout(); fig.savefig(out / "neutral_intent_hist.png", dpi=150)
    fig_ts.tight_layout(); fig_ts.savefig(out / "intent_timeseries.png", dpi=150)
    table = pd.DataFrame(rows)
    table.to_csv(out / "neutral_comparison.csv", index=False)
    print(table.to_string(index=False))
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
