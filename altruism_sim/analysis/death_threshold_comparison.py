"""解析 1: no_altruism / all_altruists / mixed_altruists の平均人口・平均死亡年齢を、死亡閾値に対して比べる。

対象: thesis_dt_{no_altruism,all_altruists,mixed_altruists}_{10,20}（それぞれ最新の結果。無いものは飛ばす）
出力（analysis/figures/）:
  dt_board<B>.png             平均人口・平均死亡年齢・生存率 vs 死亡閾値（左: <= -5、右: -5〜0）。誤差棒は試行間 SD
  dt_mixed_share_board<B>.png mixed の利他個体の割合と、利他/利己別の平均死亡年齢 vs 死亡閾値
  dt_budget_board<B>.png      エネルギー収支の各項 vs 死亡閾値。平衡では
                                個体数 × loss ≈ 食べた餌 − 分裂で捨てたエネルギー + 死亡で消えた負のエネルギー
                              なので、人口の差が「餌を多く食べた」ためか「世代交代が少なく分裂で捨てる量が少ない」
                              ためかを分けて見られる。最下段は収支から予測した人口と実測の比（≈ 1 なら収支で説明できる）
  dt_table.csv                盤面・ラベル・死亡閾値ごとの平均・SD・生存率
  dt_tests.csv                死亡閾値ごとの no_altruism vs all_altruists の Mann-Whitney U 検定（生存試行のみ）

例: python analysis/death_threshold_comparison.py --boards 10 20
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

METRICS = [("population_mean", "mean population"), ("death_age_mean", "mean age at death")]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boards", nargs="+", type=int, default=[10, 20])
    p.add_argument("--out", default=str(C.FIG_DIR))
    p.add_argument("--root", default=None, help="結果の置き場所（既定: results/）")
    p.add_argument("--prefix", default="thesis_dt_", help="実験名の先頭（本番は thesis_final_dt_）")
    args = p.parse_args(argv)
    C.ROOT = Path(args.root) if args.root else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tables, tests = [], []
    for board in args.boards:
        names = [f"{args.prefix}{m}_{board}" for m in ("no_altruism", "all_altruists", "mixed_altruists")]
        results = C.load_available(names)
        if not results:
            continue
        runs = pd.concat([C.with_labels(r, r.runs) for r in results.values()], ignore_index=True)

        # 平均人口・平均死亡年齢・生存率
        fig, axes = C.two_panel_axes(len(METRICS) + 1, f"{board}x{board} board")
        for row, (metric, ylabel) in enumerate(METRICS):
            st = C.run_stats(runs, metric)
            st.insert(0, "board", board)
            tables.append(st.rename(columns={metric: "value", f"{metric}_sd": "sd"}).assign(metric=metric))
            for lab, g in st.groupby("label", sort=False):
                C.plot_vs_threshold(axes[row], g[C.DT], g[metric], g[f"{metric}_sd"], lab)
            axes[row, 0].set_ylabel(ylabel)
        st = C.run_stats(runs, "population_mean")
        for lab, g in st.groupby("label", sort=False):
            C.plot_vs_threshold(axes[-1], g[C.DT], g["survival_rate"], None, lab)
        axes[-1, 0].set_ylabel("survival rate")
        axes[0, 1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"dt_board{board}.png", dpi=150)

        # no vs all の検定
        for dt, g in runs.groupby(C.DT):
            alive = C.survived(g)
            for metric, _ in METRICS:
                a = alive.loc[alive["label"] == "no_altruism", metric]
                b = alive.loc[alive["label"] == "all_altruists", metric]
                u, pv = C.mann_whitney(a, b)
                tests.append({"board": board, C.DT: dt, "metric": metric,
                              "no_altruism_mean": a.mean(), "all_altruists_mean": b.mean(),
                              "n_no": a.notna().sum(), "n_all": b.notna().sum(), "U": u, "p_value": pv})

        # mixed: 利他個体の割合と、利他/利己別の平均死亡年齢
        mixed = runs[runs["label"].str.startswith("mixed")].copy()
        if len(mixed):
            mixed["alt_share"] = mixed["alt_population_mean"] / mixed["population_mean"]
            fig, axes = C.two_panel_axes(3, f"mixed_altruists, {board}x{board} board")
            for row, (metric, ylabel) in enumerate([("alt_share", "altruist share (eval mean)"),
                                                    ("alt_death_age_mean", "altruists: age at death"),
                                                    ("non_death_age_mean", "non-altruists: age at death")]):
                st = C.run_stats(mixed, metric)
                for lab, g in st.groupby("label", sort=False):
                    C.plot_vs_threshold(axes[row], g[C.DT], g[metric], g[f"{metric}_sd"], lab)
                axes[row, 0].set_ylabel(ylabel)
            axes[0, 1].legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(out / f"dt_mixed_share_board{board}.png", dpi=150)

        budget(runs, board, out)

    if tables:
        pd.concat(tables, ignore_index=True).to_csv(out / "dt_table.csv", index=False)
    if tests:
        t = pd.DataFrame(tests)
        t.to_csv(out / "dt_tests.csv", index=False)
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print(t.round(4).to_string(index=False))
    print(f"saved: {out}")


def budget(runs: pd.DataFrame, board: int, out: Path) -> None:
    if "food_eaten_mean" not in runs:
        return
    runs = runs.copy()
    loss = 0.1
    runs["net_turnover_loss"] = runs["clone_energy_lost_mean"] - runs["death_energy_removed_mean"]
    runs["predicted_population"] = (runs["food_eaten_mean"] - runs["net_turnover_loss"]) / loss
    runs["predicted_over_observed"] = runs["predicted_population"] / runs["population_mean"]
    rows = [("food_eaten_mean", "food eaten / step"),
            ("food_wasted_share_mean", "share of food wasted (overwritten)"),
            ("births_mean", "births / step"),
            ("net_turnover_loss", "clone loss - death gain / step"),
            ("predicted_over_observed", "predicted / observed pop")]
    fig, axes = C.two_panel_axes(len(rows), f"{board}x{board} board: energy budget")
    for row, (metric, ylabel) in enumerate(rows):
        st = C.run_stats(runs, metric)
        for lab, g in st.groupby("label", sort=False):
            C.plot_vs_threshold(axes[row], g[C.DT], g[metric], g[f"{metric}_sd"], lab)
        axes[row, 0].set_ylabel(ylabel, fontsize=8)
    axes[0, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"dt_budget_board{board}.png", dpi=150)


if __name__ == "__main__":
    main()
