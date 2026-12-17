"""置き換わり（avoid_other の sweep）を 10x10 と 20x20 で比べ、遺伝的浮動か選択かを判断する材料にする。

個体数 N は 20x20 で約 4 倍（10x10 約 15 体、20x20 約 59 体）。予測（altsim.sweeps の docstring も参照）:
                       置き換わりが始まる率（1 世代あたり）   置き換わりにかかる世代数
  中立（浮動）          N によらない（= 突然変異率）           約 N 世代。20x20 で約 4 倍長い
  有利（選択）          N に比例。20x20 で約 4 倍高い          約 ln(N)/s 世代。20x20 で約 1.5 倍（ln59/ln15）
「始まる率」は打ち切りを考えた 1 世代あたりの率（置き換わらなかった試行も最後まで観測した世代数として数える）。
初期の遺伝子にすでに含まれていた試行（from_start）は、新しい突然変異ではないので率から除く。

対象: 同じ条件を 10x10 と 20x20 で回した実験の組（既定は本実験 thesis_<model>_{10,20}）。
      --dt を付けると死亡閾値の実験 thesis_dt_<model>_{10,20} の組（死亡閾値ごと）。
出力（analysis/figures/）:
  sweep_boards.csv   条件 × 盤面ごとの 個体数・世代の長さ・置き換わった割合・1 世代あたりの率（95% CI）・
                     始まるまで / かかった世代数（中央値）と、盤面間の比・検定
                     rate_ratio_p: 率の比の検定（置き換わり数を条件付き二項分布で比べる正確検定）
                     duration_p:   かかった世代数の Mann-Whitney U 検定
  sweep_boards.png   1 世代あたりの率と、かかった世代数を盤面ごとに並べた図

例: python analysis/sweep_board_comparison.py            # 本実験
    python analysis/sweep_board_comparison.py --dt       # 死亡閾値の実験
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import common as C
from altsim.sweeps import add_generations, sweep_rate, sweep_table

MAIN_MODELS = ("no_altruism", "all_altruists", "mixed_altruists", "evolving_altruism", "evolving_altruism_partner_obs")
DT_MODELS = ("no_altruism", "all_altruists", "mixed_altruists")


def load(prefix: str, models, boards=(10, 20)) -> pd.DataFrame:
    frames = []
    for m in models:
        for b in boards:
            res = C.load_available([f"{prefix}{m}_{b}"])
            for name, r in res.items():
                sim = r.config["simulation"]
                sw = add_generations(C.with_labels(r, sweep_table(r)), eval_start=int(sim["eval_start_step"]),
                                     total_steps=int(sim["total_steps"]))
                frames.append(sw.assign(experiment=name, board=b, model=m))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def condition_keys(sw: pd.DataFrame) -> list[str]:
    keys = ["model", "label"]
    for k in (C.DT, "transfer.amount"):
        if k in sw and sw[k].notna().any():
            keys.append(k)
    return keys


def compare(sw: pd.DataFrame) -> pd.DataFrame:
    keys = condition_keys(sw)
    rows = []
    for k, g in sw.groupby(keys, dropna=False):
        by_board = {}
        for b, gb in g.groupby("board"):
            alive = C.survived(gb)
            rate = sweep_rate(alive)
            sw_new = alive[alive["swept"].astype(bool) & ~alive["from_start"].astype(bool)]
            by_board[b] = dict(n_runs=len(gb), n_survived=len(alive), population=alive["population_mean"].mean(),
                               gen_time=alive["gen_time"].mean(), total_generations=alive["total_generations"].mean(),
                               frac_swept_by_end=alive["swept_by_end"].mean(),
                               n_from_start=int(alive["from_start"].sum()),
                               median_wait_gen=sw_new["wait_gen"].median(),
                               median_duration_gen=alive.loc[alive["swept"].astype(bool), "duration_gen"].median(),
                               durations=alive.loc[alive["swept"].astype(bool), "duration_gen"].dropna().to_numpy(),
                               **rate)
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        for b, d in by_board.items():
            for name, v in d.items():
                if name != "durations":
                    row[f"{name}_{b}"] = v
        if 10 in by_board and 20 in by_board:
            a, c = by_board[10], by_board[20]
            row["N_ratio_20_10"] = c["population"] / a["population"]
            row["rate_ratio_20_10"] = c["sweep_rate_per_gen"] / a["sweep_rate_per_gen"] if a["sweep_rate_per_gen"] else np.nan
            k_tot = a["n_events"] + c["n_events"]
            if k_tot > 0 and a["exposure_gen"] > 0 and c["exposure_gen"] > 0:
                p0 = c["exposure_gen"] / (a["exposure_gen"] + c["exposure_gen"])
                row["rate_ratio_p"] = binomtest(c["n_events"], k_tot, p0).pvalue
            row["duration_ratio_20_10"] = (c["median_duration_gen"] / a["median_duration_gen"]
                                           if a["median_duration_gen"] else np.nan)
            u, pv = C.mann_whitney(a["durations"], c["durations"])
            row["duration_p"] = pv
        rows.append(row)
    return pd.DataFrame(rows)


def plot(tab: pd.DataFrame, out: Path, title: str) -> None:
    keys = [k for k in condition_keys(tab.assign(model=tab["model"])) if k != "model"]
    names = [" ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in r[keys]) for _, r in tab.iterrows()]
    x = np.arange(len(tab))
    fig, axes = plt.subplots(2, 1, figsize=(max(6, 0.6 * len(tab) + 2), 6.5), sharex=True)
    for off, b, color in ((-0.15, 10, "tab:blue"), (0.15, 20, "tab:orange")):
        if f"sweep_rate_per_gen_{b}" not in tab:
            continue
        y = tab[f"sweep_rate_per_gen_{b}"].to_numpy(float)
        err = np.vstack([y - tab[f"rate_lo_{b}"], tab[f"rate_hi_{b}"] - y])
        axes[0].errorbar(x + off, y, yerr=err, fmt="o", color=color, capsize=2, label=f"{b}x{b}")
        axes[1].plot(x + off, tab[f"median_duration_gen_{b}"], "o", color=color, label=f"{b}x{b}")
    axes[0].set_ylabel("sweeps started per generation\n(95% CI, censored)")
    axes[1].set_ylabel("median sweep duration\n(generations)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    axes[0].legend(fontsize=8)
    axes[0].set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dt", action="store_true", help="死亡閾値の実験（thesis_dt_*）を比べる")
    p.add_argument("--prefix", default=None, help="実験名の接頭辞（既定: thesis_ または thesis_dt_）")
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--out", default=str(C.FIG_DIR))
    p.add_argument("--root", default=None, help="結果の置き場所（既定: results/）")
    args = p.parse_args(argv)
    C.ROOT = Path(args.root) if args.root else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or ("thesis_dt_" if args.dt else "thesis_")
    models = args.models or (DT_MODELS if args.dt else MAIN_MODELS)
    sw = load(prefix, models)
    if not len(sw):
        print("no results")
        return
    tab = compare(sw)
    tag = "_dt" if args.dt else ""
    tab.to_csv(out / f"sweep_boards{tag}.csv", index=False)
    plot(tab, out / f"sweep_boards{tag}.png", f"10x10 vs 20x20 ({prefix}*)")
    cols = [c for c in tab.columns if any(c.startswith(s) for s in (
        "model", "label", C.DT, "transfer", "population_", "gen_time_", "frac_swept", "sweep_rate_per_gen",
        "median_duration_gen", "N_ratio", "rate_ratio", "duration_ratio", "duration_p"))]
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(tab[cols].round(4).to_string(index=False))
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
