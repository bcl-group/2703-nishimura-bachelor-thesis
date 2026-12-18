"""解析 2: なぜ利他集団は存続に有利なのか。「集団で移動し、餌との遭遇率を上げている」かを調べる。

死亡閾値スイープ（thesis_dt_*）の各試行について、評価区間の平均を比べる。
  food_wasted_share    発生した餌のうち、食べられる前に上書きされて無駄になった割合（集団としての採餌の下手さ）
  eat_rate             餌を食べた個体の割合。平衡ではほぼ 供給量/個体数 なので、個体数の多い集団ほど低くなる
                       （採餌の上手さの比較には food_wasted_share を使う）
  neighbor_rate        周囲 3x3 に他個体が居た個体の割合（群れの度合い）
  pop_vmr              【偏りの主な指標】9 近傍個体数の 分散÷平均。ランダム配置で 1 - 9/マス数（約 1）、大きいほど固まっている
  pop_vmr_rel          pop_vmr をランダム配置の基準で割った値（基準 = 1）。盤面をまたいで比べるとき、図にはこちらを使う
  pop_cv               補助（個体数が多いほど小さくなるので、個体数の違う集団の比較には向かない）
  corr_pop_food_pre    移動後の人口密度と、同じステップの食べる前の餌密度のマス単位の相関
  food_exposure_ratio_pre  個体の居る場所の（食べる前の）餌密度 / 盤面平均（> 1 なら餌の多い所に来ている）
  （_pre の無いものはステップ終了時＝食べた後の餌で計算。定義は altsim.spatial を参照）
  （空間の指標は maps/*.npz から。altsim.spatial を参照）

出力（analysis/figures/）:
  spatial_board<B>.png            上の指標 vs 死亡閾値（左: <= -5、右: -5〜0）
  spatial_ts_board<B>_dt<D>.png   死亡閾値 D での時間推移（人口・行動割合・eat_rate・neighbor_rate・pop_vmr・corr）
  spatial_maps_board<B>_dt<D>.png 死亡閾値 D・試行 0 の最後の記録の人口密度・餌密度マップ（モデルごと）
  spatial_runs.csv                試行単位の表（再計算を避けるためのキャッシュにもなる）
  spatial_tests.csv               死亡閾値ごとの no_altruism vs all_altruists の Mann-Whitney U 検定

例: python analysis/spatial_analysis.py --boards 10 20 --example-threshold -2.5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
from altsim.metrics import action_labels
from altsim.results import load_maps
from altsim.spatial import run_level_spatial, spatial_timeseries

METRICS = [
    ("food_wasted_share_mean", "share of food wasted (overwritten)"),
    ("eat_rate_mean", "eat rate (~supply/pop)"),
    ("neighbor_rate_mean", "neighbor rate"),
    ("pop_vmr_rel_mean", "clustering: VMR / random (=1)"),
    ("pop_cv_mean", "pop CV (aux.)"),
    ("corr_pop_food_pre_mean", "corr(pop, food before eating)"),
    ("food_exposure_ratio_pre_mean", "food exposure (before eating)"),
    ("corr_pop_food_mean", "corr(pop, food after step)"),
    ("food_exposure_ratio_mean", "food exposure (after step)"),
]
MODELS = ("no_altruism", "all_altruists", "mixed_altruists")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boards", nargs="+", type=int, default=[10, 20])
    p.add_argument("--example-threshold", type=float, default=-2.5,
                   help="時間推移とマップの例を描く死亡閾値")
    p.add_argument("--out", default=str(C.FIG_DIR))
    p.add_argument("--root", default=None, help="結果の置き場所（既定: results/）")
    p.add_argument("--prefix", default="thesis_dt_", help="実験名の先頭（本番は thesis_final_dt_）")
    args = p.parse_args(argv)
    C.ROOT = Path(args.root) if args.root else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_runs, tests = [], []
    for board in args.boards:
        results = C.load_available([f"{args.prefix}{m}_{board}" for m in MODELS])
        if not results:
            continue
        runs = pd.concat([C.with_labels(r, run_level_spatial(r)).assign(experiment=name, board=board)
                          for name, r in results.items()], ignore_index=True)
        all_runs.append(runs)

        # 指標 vs 死亡閾値
        fig, axes = C.two_panel_axes(len(METRICS), f"{board}x{board} board: spatial / foraging", width=10)
        for row, (metric, ylabel) in enumerate(METRICS):
            st = C.run_stats(runs, metric)
            for lab, g in st.groupby("label", sort=False):
                C.plot_vs_threshold(axes[row], g[C.DT], g[metric], g[f"{metric}_sd"], lab)
            axes[row, 0].set_ylabel(ylabel, fontsize=8)
        axes[0, 1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"spatial_board{board}.png", dpi=150)
        plt.close(fig)

        for dt, g in runs.groupby(C.DT):
            alive = C.survived(g)
            for metric, _ in METRICS:
                a = alive.loc[alive["label"] == "no_altruism", metric]
                b = alive.loc[alive["label"] == "all_altruists", metric]
                u, pv = C.mann_whitney(a, b)
                tests.append({"board": board, C.DT: dt, "metric": metric, "no_altruism_mean": a.mean(),
                              "all_altruists_mean": b.mean(), "U": u, "p_value": pv})

        example(results, board, args.example_threshold, out)

    if all_runs:
        pd.concat(all_runs, ignore_index=True).to_csv(out / "spatial_runs.csv", index=False)
    if tests:
        t = pd.DataFrame(tests)
        t.to_csv(out / "spatial_tests.csv", index=False)
        with pd.option_context("display.width", 200, "display.max_rows", 400):
            print(t.round(4).to_string(index=False))
    print(f"saved: {out}")


def example(results, board: int, dt: float, out: Path) -> None:
    """死亡閾値 dt の 1 条件について、時間推移（試行平均）と密度マップの例を描く。"""
    conds = []   # (label, Results, condition_id)
    for r in results.values():
        runs = C.with_labels(r, r.runs)
        for lab, g in runs[np.isclose(runs[C.DT], dt)].groupby("label", sort=False):
            conds.append((lab, r, int(g["condition_id"].iloc[0])))
    if not conds:
        print(f"[skip] no condition with death threshold {dt} on board {board}")
        return

    # 時間推移
    labels = action_labels(next(iter(results.values())).config)
    spatial_cols = ("pop_vmr_rel", "pop_cv", "corr_pop_food_pre", "food_exposure_ratio_pre")
    panels = ["population", "food_eaten", "eat_rate", "neighbor_rate", "births", *spatial_cols] + [f"rate_{a}" for a in labels]
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.6 * nrow), squeeze=False)
    fig.suptitle(f"{board}x{board} board, death threshold {dt:g} (mean ± SD over runs)")
    for lab, r, cid in conds:
        ts = r.timeseries[r.timeseries["condition_id"] == cid] if r.timeseries is not None else pd.DataFrame()
        sp = spatial_timeseries(r, cid)
        for k, col in enumerate(panels):
            src = sp if col in spatial_cols else ts
            if col not in src:
                continue
            s = src.groupby("step")[col].agg(["mean", "std"])
            ax = axes.flat[k]
            ax.plot(s.index, s["mean"], label=lab, lw=1, color=C.STYLE.get(lab, {}).get("color"))
            ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], alpha=0.15,
                            color=C.STYLE.get(lab, {}).get("color"))
            ax.set_title(col, fontsize=9)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"spatial_ts_board{board}_dt{dt:g}.png", dpi=150)
    plt.close(fig)

    # 密度マップ（試行 0、最後の記録）
    fig, axes = plt.subplots(2, len(conds), figsize=(3.2 * len(conds), 6), squeeze=False)
    for j, (lab, r, cid) in enumerate(conds):
        try:
            m = load_maps(r, cid, 0)
        except FileNotFoundError:
            continue
        food = m.food_pre_density if m.food_pre_density is not None else m.food_density
        for i, (data, name) in enumerate(((m.pop_density[-1], "population"), (food[-1], "food (before eating)"))):
            im = axes[i, j].imshow(data, cmap="viridis")
            axes[i, j].set_title(f"{lab}\n{name} density, step {m.steps[-1]}", fontsize=8)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            fig.colorbar(im, ax=axes[i, j], fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / f"spatial_maps_board{board}_dt{dt:g}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
