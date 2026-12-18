"""行動の置き換わり（avoid_other の selective sweep）の解析。定義は altsim.sweeps を参照。

1. 条件ごと（実験・ラベル・死亡閾値・盤面）に「置き換わった試行の割合」を出す。
   置き換わりやすさが no と all で違うと、置き換わった試行だけで比べたときに偏るので、まずこれを確認する。
2. 試行ごとに置き換わりの時点（onset / complete）を特定し、指標を「前（pre）」と「後（post）」の期間に分けて計算する。
   評価区間の途中で置き換わった試行も、前と後に正しく分かれる（transition の期間は使わない）。

出力（analysis/figures/）:
  sweep_conditions.csv     条件ごとの試行数・生存数・置き換わった割合（評価区間の開始までに / 最後までに）・
                           途中で終わった試行数・不安定な試行数・complete の中央値、
                           世代の長さ（gen_time）・評価区間 / 全期間で経過した世代数・1 世代あたりの置き換わり率（95% CI）・
                           始まるまで / かかった世代数の中央値
  sweep_tests.csv          no_altruism vs all_altruists の置き換わった割合の Fisher の正確検定（盤面・死亡閾値ごと）
  sweep_runs.csv           試行ごとの onset / complete など
  sweep_phase_runs.csv     試行 × 期間（pre / post）ごとの指標の平均
  sweep_fraction_board<B>.png      置き換わった割合・世代の長さ・評価区間の世代数・1 世代あたりの置き換わり率 vs 死亡閾値
  sweep_phase_board<B>.png         指標の pre / post vs 死亡閾値（実線 pre、破線 post）。各点は生存試行の平均
  sweep_curves_board<B>_dt<D>.png  死亡閾値 D での「complete までの累積割合」（置き換わりの起きやすさの時間推移）

例:
  python analysis/sweep_analysis.py                      # thesis_dt_*（死亡閾値の実験）
  python analysis/sweep_analysis.py --start 0            # 評価区間に限らず全期間で pre / post を計算
  python analysis/sweep_analysis.py --experiments thesis_no_altruism_10 thesis_all_altruists_10
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

import common as C
from altsim.sweeps import add_generations, phase_means, sweep_rate, sweep_table

PHASE_METRICS = [
    ("pop_vmr_rel", "clustering VMR / random"),
    ("neighbor_rate", "neighbor rate"),
    ("corr_pop_food_pre", "corr(pop, food before eating)"),
    ("food_exposure_ratio_pre", "food exposure (before eating)"),
    ("food_wasted_share", "share of food wasted (overwritten)"),
    ("population", "population"),
    ("births", "births / step"),
]
MODELS = ("no_altruism", "all_altruists", "mixed_altruists")


def load_tables(results: dict, start: int | None):
    sw_all, ph_all = [], []
    for name, r in results.items():
        board = int(r.config["world"]["field_size"])
        sim = r.config["simulation"]
        sw = add_generations(C.with_labels(r, sweep_table(r)), eval_start=int(sim["eval_start_step"]),
                             total_steps=int(sim["total_steps"])).assign(experiment=name, board=board)
        ph = phase_means(r, sw, start=start)
        ph["food_wasted_share"] = ph["food_overwritten"] / (ph["food_added"] + ph["food_overwritten"])
        sw_all.append(sw)
        ph_all.append(ph)
    return pd.concat(sw_all, ignore_index=True), pd.concat(ph_all, ignore_index=True)


def condition_table(sw: pd.DataFrame) -> pd.DataFrame:
    keys = ["board", "experiment", "label"] + ([C.DT] if C.DT in sw else [])
    rows = []
    for k, g in sw.groupby(keys, dropna=False):
        alive = C.survived(g)
        rows.append({**dict(zip(keys, k)), "n_runs": len(g), "n_survived": len(alive),
                     "frac_swept_by_eval_start": alive["swept_by_eval_start"].mean() if len(alive) else np.nan,
                     "frac_swept_by_end": alive["swept_by_end"].mean() if len(alive) else np.nan,
                     "n_swept_during_eval": int((alive["eval_phase"] == "during_eval").sum()),
                     "n_in_progress_at_end": int(alive["in_progress_at_end"].sum()),
                     "n_unstable": int((alive["n_up_crossings"] >= 2).sum()),
                     "median_complete_step": alive["complete_step"].median(),
                     # 世代（1 世代 = 平均個体数 / 出生数 = 平均寿命。altsim.sweeps を参照）
                     "gen_time_mean": alive["gen_time"].mean(),
                     "eval_generations_mean": alive["eval_generations"].mean(),
                     "total_generations_mean": alive["total_generations"].mean(),
                     "n_from_start": int(alive["from_start"].sum()),
                     "median_wait_gen": alive["wait_gen"].median(),
                     "median_duration_gen": alive["duration_gen"].median(),
                     **sweep_rate(alive)})
    return pd.DataFrame(rows)


def fisher_tests(sw: pd.DataFrame) -> pd.DataFrame:
    if C.DT not in sw:
        return pd.DataFrame()
    rows = []
    for (board, dt), g in sw.groupby(["board", C.DT]):
        alive = C.survived(g)
        a = alive[alive["label"] == "no_altruism"]
        b = alive[alive["label"] == "all_altruists"]
        if not len(a) or not len(b):
            continue
        for col in ("swept_by_eval_start", "swept_by_end"):
            table = [[int(a[col].sum()), int((~a[col]).sum())], [int(b[col].sum()), int((~b[col]).sum())]]
            odds, p = fisher_exact(table)
            rows.append({"board": board, C.DT: dt, "measure": col, "no_swept": table[0][0], "no_n": len(a),
                         "all_swept": table[1][0], "all_n": len(b), "odds_ratio": odds, "p_value": p})
    return pd.DataFrame(rows)


def main(argv=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # 空の期間の平均（NaN になる）など
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boards", nargs="+", type=int, default=[10, 20])
    p.add_argument("--experiments", nargs="+", default=None,
                   help="実験名（既定: thesis_dt_{no_altruism,all_altruists,mixed_altruists}_{盤面}）")
    p.add_argument("--start", type=int, default=None,
                   help="pre / post の計算に使う最初の step（既定: eval_start_step。0 で全期間）")
    p.add_argument("--example-threshold", type=float, default=-2.5)
    p.add_argument("--out", default=str(C.FIG_DIR))
    p.add_argument("--root", default=None, help="結果の置き場所（既定: results/）")
    p.add_argument("--prefix", default="thesis_dt_", help="実験名の先頭（本番は thesis_final_dt_）")
    args = p.parse_args(argv)
    C.ROOT = Path(args.root) if args.root else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    names = args.experiments or [f"{args.prefix}{m}_{b}" for b in args.boards for m in MODELS]
    results = C.load_available(names)
    if not results:
        return
    sw, ph = load_tables(results, args.start)
    sw.to_csv(out / "sweep_runs.csv", index=False)
    ph.to_csv(out / "sweep_phase_runs.csv", index=False)
    cond = condition_table(sw)
    cond.to_csv(out / "sweep_conditions.csv", index=False)
    tests = fisher_tests(sw)
    if len(tests):
        tests.to_csv(out / "sweep_tests.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(cond.round(3).to_string(index=False))
        if len(tests):
            print(tests.round(4).to_string(index=False))

    if C.DT in sw:
        for board, gb in sw.groupby("board"):
            fraction_plot(gb, board, out)
            phase_plot(ph[ph["board"] == board] if "board" in ph else ph, board, out)
            curves_plot(gb, board, args.example_threshold, out)
    print(f"saved: {out}")


def fraction_plot(sw: pd.DataFrame, board: int, out: Path) -> None:
    fig, axes = C.two_panel_axes(5, f"{board}x{board} board: avoid_other sweeps (per step and per generation)")
    for row, col in enumerate(("swept_by_eval_start", "swept_by_end")):
        st = C.run_stats(sw.assign(**{col: sw[col].astype(float)}), col)
        for lab, g in st.groupby("label", sort=False):
            C.plot_vs_threshold(axes[row], g[C.DT], g[col], None, lab)
        axes[row, 0].set_ylabel(col.replace("_", " "), fontsize=8)
        axes[row, 0].set_ylim(-0.05, 1.05)
    for row, (col, ylabel) in enumerate((("gen_time", "generation time (steps)"),
                                         ("eval_generations", "generations in eval window")), start=2):
        st = C.run_stats(sw, col)
        for lab, g in st.groupby("label", sort=False):
            C.plot_vs_threshold(axes[row], g[C.DT], g[col], g[f"{col}_sd"], lab)
        axes[row, 0].set_ylabel(ylabel, fontsize=8)
    rates = []
    for (lab, dt), g in sw.groupby(["label", C.DT], sort=False):
        rates.append({"label": lab, C.DT: dt, **sweep_rate(C.survived(g))})
    rates = pd.DataFrame(rates)
    for lab, g in rates.groupby("label", sort=False):
        err = np.vstack([g["sweep_rate_per_gen"] - g["rate_lo"], g["rate_hi"] - g["sweep_rate_per_gen"]])
        x = g[C.DT].to_numpy(float)
        for ax, mask in ((axes[4, 0], x <= C.SPLIT), (axes[4, 1], x >= C.SPLIT)):
            if mask.any():
                ax.errorbar(x[mask], g["sweep_rate_per_gen"].to_numpy()[mask], yerr=err[:, mask], label=lab,
                            capsize=2, ms=4, lw=1.2, **C.STYLE.get(lab, {}))
    axes[4, 0].set_ylabel("sweeps per generation\n(95% CI)", fontsize=8)
    axes[0, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"sweep_fraction_board{board}.png", dpi=150)
    plt.close(fig)


def phase_plot(ph: pd.DataFrame, board: int, out: Path) -> None:
    alive = C.survived(ph)
    fig, axes = C.two_panel_axes(len(PHASE_METRICS), f"{board}x{board} board: before (solid) / after (dashed) the sweep")
    for row, (metric, ylabel) in enumerate(PHASE_METRICS):
        if metric not in alive:
            continue
        for phase, ls in (("pre", "-"), ("post", "--")):
            sub = alive[alive["phase"] == phase]
            if not len(sub):
                continue
            st = C.run_stats(sub, metric)
            for lab, g in st.groupby("label", sort=False):
                style = dict(C.STYLE.get(lab, {}))
                style["ls"] = ls
                x = g[C.DT].to_numpy(float)
                for ax, mask in ((axes[row, 0], x <= C.SPLIT), (axes[row, 1], x >= C.SPLIT)):
                    if mask.any():
                        ax.errorbar(x[mask], g[metric].to_numpy()[mask], yerr=g[f"{metric}_sd"].to_numpy()[mask],
                                    label=f"{lab} {phase}", capsize=2, ms=3, lw=1, **style)
        axes[row, 0].set_ylabel(ylabel, fontsize=8)
    axes[0, 1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / f"sweep_phase_board{board}.png", dpi=150)
    plt.close(fig)


def curves_plot(sw: pd.DataFrame, board: int, dt: float, out: Path) -> None:
    g = C.survived(sw[np.isclose(sw[C.DT], dt)])
    if not len(g):
        return
    total = int(g["total_steps"].max())
    steps = np.linspace(0, total, 201)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for lab, gl in g.groupby("label", sort=False):
        cs = gl["complete_step"].to_numpy(float)
        frac = [(cs <= s).sum() / len(gl) for s in steps]
        ax.step(steps, frac, where="post", label=f"{lab} (n={len(gl)})", color=C.STYLE.get(lab, {}).get("color"))
    ax.set_xlabel("step")
    ax.set_ylabel("cumulative share swept")
    ax.set_title(f"{board}x{board}, death threshold {dt:g}", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"sweep_curves_board{board}_dt{dt:g}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
