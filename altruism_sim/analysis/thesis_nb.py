"""analysis/thesis_results.ipynb で使う読み込み・集計・作図の関数（卒論本番: thesis_final_dt_*_10）。

ノートブックには解説と考察を書き、計算と図の細部はここにまとめる。
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.stats import binomtest, mannwhitneyu

from altsim.results import Results, load_maps, load_results
from altsim.spatial import run_level_spatial
from altsim.sweeps import sweep_table

warnings.filterwarnings("ignore", category=RuntimeWarning)

DT = "energy.death_threshold"
PREFIX = "thesis_final_dt_"
BOARD = 10
LOSS = 0.1
CACHE = Path(__file__).resolve().parent / "cache"

# 色: 既定の分類色の順番どおり（no = 1 番の青、all = 2 番の橙）。mixed は 3 番の緑を濃さで 3 段に分ける
COLORS = {
    "no_altruism": "#257de0",
    "all_altruists": "#f47230",
    "mixed 3:7": "#7fdcc8",
    "mixed 5:5": "#00b894",
    "mixed 7:3": "#00735c",
    # mixed の試行を、最後に残った型で分けたもの（no / all とは別の図で使う）
    "alt_won": "#6a4ce2",
    "non_won": "#00b894",
}
MARKERS = {"no_altruism": "o", "all_altruists": "s", "mixed 3:7": "^", "mixed 5:5": "^", "mixed 7:3": "^",
           "alt_won": "D", "non_won": "v"}
NAMES = {"no_altruism": "no（利他なし）", "all_altruists": "all（全員利他）",
         "mixed 3:7": "mixed 3:7", "mixed 5:5": "mixed 5:5", "mixed 7:3": "mixed 7:3",
         "alt_won": "mixed で利他が残った試行", "non_won": "mixed で利己が残った試行"}
NO_ALL = ["no_altruism", "all_altruists"]
ACTIONS = {"rate_approach_food": "餌に近づく", "rate_approach_other": "他個体に近づく",
           "rate_avoid_food": "餌を避ける", "rate_avoid_other": "他個体を避ける", "rate_random": "ランダム移動"}


def setup_style() -> None:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Noto Sans CJK JP", "Noto Sans CJK TC", "IPAexGothic", "IPAGothic"):
        if cand in names:
            matplotlib.rcParams["font.family"] = cand
            break
    matplotlib.rcParams.update({
        "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "axes.edgecolor": "#888888", "axes.labelcolor": "#191919", "xtick.color": "#666666",
        "ytick.color": "#666666", "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 5,
    })


# --------------------------------------------------------------------------- 読み込み

def ratio_label(k: int, n: int) -> str:
    a = round(10 * k / n)
    return f"mixed {a}:{10 - a}"


def load_all(models=("no_altruism", "all_altruists", "mixed_altruists")) -> dict[str, Results]:
    out = {}
    for m in models:
        try:
            out[m] = load_results(f"{PREFIX}{m}_{BOARD}")
        except FileNotFoundError:
            print(f"（{m} の結果はまだありません）")
    return out


def labelled(r: Results, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    model = r.config["model"]
    if model == "mixed_altruists":
        n = int(r.config["world"]["initial_agents"])
        k = r.runs.groupby("condition_id")["altruism.initial_altruists"].first()
        df["label"] = df["condition_id"].map(lambda c: ratio_label(int(k[c]), n))
    else:
        df["label"] = model
    dts = r.runs.groupby("condition_id")[DT].first()
    df[DT] = df["condition_id"].map(dts)
    return df


def runs_table(res: dict[str, Results]) -> pd.DataFrame:
    """全モデルの runs.csv（ラベル・寿命・世代交代の損失を足したもの）。"""
    frames = []
    for r in res.values():
        d = labelled(r, r.runs)
        d["lifespan"] = d["population_mean"] / d["births_mean"].where(d["births_mean"] > 0)
        d["turnover_loss"] = d["clone_energy_lost_mean"] - d["death_energy_removed_mean"]
        d["pop_lost_turnover"] = d["turnover_loss"] / LOSS
        d["pop_lost_waste"] = d["food_overwritten_mean"] / LOSS
        d["pop_ceiling"] = (d["food_added_mean"] + d["food_overwritten_mean"]) / LOSS
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def spatial_table(res: dict[str, Results]) -> pd.DataFrame:
    """試行ごとの評価区間の空間指標（maps から計算。analysis/cache/ に保存して再利用する）。"""
    CACHE.mkdir(exist_ok=True)
    frames = []
    for r in res.values():
        f = CACHE / f"spatial_{r.path.parent.name}_{r.path.name}.csv"
        if f.exists():
            d = pd.read_csv(f)
        else:
            d = run_level_spatial(r)
            d.to_csv(f, index=False)
        frames.append(labelled(r, d[[c for c in d.columns if c != "label"]]))
    return pd.concat(frames, ignore_index=True)


def window_series(res: dict[str, Results], width: int = 100_000) -> pd.DataFrame:
    """100k ステップ区間ごとの試行平均（人口・寿命・行動の割合）。収束の確認用。"""
    rows = []
    for r in res.values():
        ts = labelled(r, r.timeseries)
        ts["win"] = ((ts["step"] - 1) // width + 1) * width
        g = ts[ts["step"] > 1].groupby(["label", DT, "run_id", "win"])
        m = g[["population", "births", "rate_avoid_other", "rate_approach_food"]].mean()
        m["lifespan"] = m["population"] / m["births"].where(m["births"] > 0)
        rows.append(m.reset_index())
    return pd.concat(rows, ignore_index=True)


def sweeps(res: dict[str, Results]) -> pd.DataFrame:
    frames = []
    for r in res.values():
        frames.append(labelled(r, sweep_table(r)))
    return pd.concat(frames, ignore_index=True)


def mixed_final(res: dict[str, Results]) -> pd.DataFrame:
    """mixed の各試行の、最後の記録での利他個体の割合（全滅した試行は NaN）。"""
    if "mixed_altruists" not in res:
        return pd.DataFrame()
    r = res["mixed_altruists"]
    ts = labelled(r, r.timeseries)
    last = ts.sort_values("step").groupby(["condition_id", "run_id"]).tail(1)
    last = last.assign(alt_share=last["alt_population"] / last["population"].where(last["population"] > 0))
    n = int(r.config["world"]["initial_agents"])
    k = r.runs.groupby("condition_id")["altruism.initial_altruists"].first()
    last["initial_share"] = last["condition_id"].map(lambda c: k[c] / n)
    return last[["label", DT, "condition_id", "run_id", "step", "population", "alt_population",
                 "alt_share", "initial_share"]]


# --------------------------------------------------------------------------- 集計・検定

def summarize(df: pd.DataFrame, cols: list[str], alive_only: bool = True) -> pd.DataFrame:
    """ラベル × 死亡閾値ごとの平均と 95% 信頼区間の半幅（全滅した試行は除く）。"""
    d = df[~df["is_extinct"].astype(bool)] if alive_only and "is_extinct" in df else df
    out = []
    for (lab, dt), g in d.groupby(["label", DT]):
        row = {"label": lab, DT: dt, "n": len(g)}
        for c in cols:
            v = g[c].dropna()
            row[c] = v.mean()
            row[c + "_ci"] = 1.96 * v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else np.nan
        out.append(row)
    return pd.DataFrame(out)


def compare(df: pd.DataFrame, col: str, a: str = "no_altruism", b: str = "all_altruists") -> pd.DataFrame:
    """死亡閾値ごとの a と b の平均と Mann-Whitney U 検定（全滅した試行は除く）。"""
    d = df[~df["is_extinct"].astype(bool)] if "is_extinct" in df else df
    rows = []
    for dt, g in d.groupby(DT):
        x = g.loc[g["label"] == a, col].dropna()
        y = g.loc[g["label"] == b, col].dropna()
        p = mannwhitneyu(x, y).pvalue if len(x) > 1 and len(y) > 1 else np.nan
        rows.append({DT: dt, a: x.mean(), b: y.mean(), "p": p})
    return pd.DataFrame(rows).set_index(DT)


def fixation_table(mf: pd.DataFrame) -> pd.DataFrame:
    """mixed: 利他が全体を占めた試行の割合と、中立（= 初期割合）からのずれの二項検定。"""
    rows = []
    for (lab, dt), g in mf.groupby(["label", DT]):
        alive = g.dropna(subset=["alt_share"])
        fixed_alt = int((alive["alt_share"] == 1).sum())
        fixed_non = int((alive["alt_share"] == 0).sum())
        p0 = float(g["initial_share"].iloc[0])
        decided = fixed_alt + fixed_non
        p = binomtest(fixed_alt, decided, p0).pvalue if decided else np.nan
        rows.append({"label": lab, DT: dt, "initial_share": p0, "runs": len(g), "extinct": len(g) - len(alive),
                     "alt_fixed": fixed_alt, "non_fixed": fixed_non, "not_fixed": len(alive) - decided,
                     "alt_share_mean": alive["alt_share"].mean(),
                     "alt_fixed_frac": fixed_alt / decided if decided else np.nan, "p_vs_neutral": p})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 作図

def _order(labels):
    return [k for k in COLORS if k in set(labels)]


def two_axes(nrows: int = 1, height: float = 3.0, sharey: bool = True):
    """左: 死亡閾値 -125〜-5（粗い刻み）、右: -4.5〜-0.5（細かい刻み）。-5 は左だけに描く。"""
    fig, axes = plt.subplots(nrows, 2, figsize=(10, height * nrows), squeeze=False, sharey="row" if sharey else False,
                             gridspec_kw={"width_ratios": [1.6, 1]})
    for ax in axes[-1]:
        ax.set_xlabel("死亡閾値")
    return fig, axes


def plot_metric(axes_row, summ: pd.DataFrame, col: str, ylabel: str, labels=None, ci: bool = True):
    labels = _order(summ["label"]) if labels is None else labels
    for lab in labels:
        s = summ[summ["label"] == lab].sort_values(DT)
        for ax, mask in ((axes_row[0], s[DT] <= -5), (axes_row[1], s[DT] > -5)):
            e = s[mask]
            ax.errorbar(e[DT], e[col], yerr=e[col + "_ci"] if ci and col + "_ci" in e else None,
                        color=COLORS[lab], marker=MARKERS[lab], label=NAMES[lab], capsize=2,
                        ls="--" if lab.startswith("mixed") else "-")
    axes_row[0].set_ylabel(ylabel)


def legend(fig, axes):
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))


def plot_convergence(ws: pd.DataFrame, dts=(-125, -25, -5, -0.5), eval_start: int = 900_000):
    cols = [("population", "人口"), ("lifespan", "寿命（人口÷出生数）"), ("rate_avoid_other", "他個体を避ける割合")]
    fig, axes = plt.subplots(len(cols), len(dts), figsize=(3 * len(dts), 2.4 * len(cols)), squeeze=False,
                             sharex=True, sharey="row")
    m = ws.groupby(["label", DT, "win"])[[c for c, _ in cols]].mean().reset_index()
    for j, dt in enumerate(dts):
        for i, (c, name) in enumerate(cols):
            ax = axes[i, j]
            for lab in _order(m["label"]):
                e = m[(m["label"] == lab) & (m[DT] == dt)]
                ax.plot(e["win"] / 1e3, e[c], color=COLORS[lab], label=NAMES[lab], marker=MARKERS[lab], ms=3)
            ax.axvspan(eval_start / 1e3, 1000, color="#f0f0f0", zorder=0)
            if i == 0:
                ax.set_title(f"死亡閾値 {dt:g}")
            if j == 0:
                ax.set_ylabel(name)
            if c == "lifespan":
                ax.set_yscale("log")
    for ax in axes[-1]:
        ax.set_xlabel("ステップ（千、10 万区間の終わり）")
    legend(fig, axes)
    return fig


def plot_budget(rt: pd.DataFrame, labels=None):
    s = summarize(rt, ["population_mean", "pop_ceiling", "pop_lost_turnover", "pop_lost_waste"])
    fig, axes = two_axes(2, 3.0)
    plot_metric(axes[0], s, "pop_lost_turnover", "世代交代で失う分\n（人口換算）", labels)
    plot_metric(axes[1], s, "pop_lost_waste", "餌の無駄で失う分\n（人口換算）", labels)
    legend(fig, axes)
    return fig


def plot_density_maps(res: dict[str, Results], dt: float, run_id: int = 0):
    """死亡閾値 dt・試行 run_id の最後の記録の人口（9 近傍の個体数）と餌（食べる前）のマップ。"""
    models = [m for m in ("no_altruism", "all_altruists") if m in res]
    fig, axes = plt.subplots(2, len(models), figsize=(3.4 * len(models), 6.4), squeeze=False)
    for j, m in enumerate(models):
        r = res[m]
        cid = int(r.runs.loc[r.runs[DT] == dt, "condition_id"].iloc[0])
        mp = load_maps(r, cid, run_id)
        t = len(mp.steps) - 1
        for i, (arr, name, cmap) in enumerate(((mp.pop_sum[t], "人口（9 近傍の個体数）", "Blues"),
                                                (mp.food_pre_sum[t], "餌（9 近傍、食べる前）", "Greens"))):
            im = axes[i, j].imshow(arr, cmap=cmap, vmin=0)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([]); axes[i, j].grid(False)
            axes[i, j].set_title(f"{NAMES[m]}\n{name}" if i == 0 else name, fontsize=9)
            fig.colorbar(im, ax=axes[i, j], fraction=0.046)
    fig.suptitle(f"死亡閾値 {dt:g}、試行 {run_id}、ステップ {int(mp.steps[t]):,}")
    fig.tight_layout()
    return fig


def mixed_timecourse(res: dict[str, Results]) -> pd.DataFrame:
    """mixed の各試行の、記録ごとの利他個体の割合と、どちらかが全体を占めた（固定した）ステップ。"""
    if "mixed_altruists" not in res:
        return pd.DataFrame()
    r = res["mixed_altruists"]
    ts = labelled(r, r.timeseries)
    ts = ts[ts["population"] > 0].copy()
    ts["alt_share"] = ts["alt_population"] / ts["population"]
    fixed = ts[(ts["alt_share"] == 0) | (ts["alt_share"] == 1)]
    first = fixed.groupby(["label", DT, "run_id"])["step"].min().rename("fix_step")
    return ts.join(first, on=["label", DT, "run_id"])


def plot_mixed_timecourse(tc: pd.DataFrame, dts=(-45.0, -2.5), until: int = 50_000):
    fig, axes = plt.subplots(1, len(dts), figsize=(4.6 * len(dts), 3.2), sharey=True, squeeze=False)
    for ax, dt in zip(axes[0], dts):
        e = tc[(tc[DT] == dt) & (tc["step"] <= until)]
        m = e.groupby(["label", "step"])["alt_share"].mean().reset_index()
        for lab in _order(m["label"]):
            g = m[m["label"] == lab]
            ax.plot(g["step"] / 1e3, g["alt_share"], color=COLORS[lab], label=NAMES[lab])
            p0 = {"mixed 3:7": 0.3, "mixed 5:5": 0.5, "mixed 7:3": 0.7}[lab]
            ax.axhline(p0, color=COLORS[lab], lw=1, ls=":")
        ax.set_title(f"死亡閾値 {dt:g}")
        ax.set_xlabel("ステップ（千）")
    axes[0][0].set_ylabel("利他個体の割合\n（30 試行の平均）")
    legend(fig, axes)
    return fig


def mixed_outcome_runs(rt: pd.DataFrame, mf: pd.DataFrame) -> pd.DataFrame:
    """mixed の試行（3 つの比率をまとめる）を、最後に残った型で分けた表。label = alt_won / non_won。

    全滅した試行は、最後に残った型が分からないので除く（数は extinct_by_threshold で別に数える）。
    利他か利己への固定は最初の数万ステップで終わるので、評価区間の値はほぼ「その型だけの集団」の値になる。
    """
    m = rt[rt["label"].str.startswith("mixed")].merge(
        mf[["label", DT, "run_id", "alt_share"]], on=["label", DT, "run_id"])
    m = m.rename(columns={"label": "ratio"})
    m["label"] = np.select([m["alt_share"] == 1, m["alt_share"] == 0], ["alt_won", "non_won"], "undecided")
    return m


# --------------------------------------------------------------------------- 進化モデル（evolving / partner_obs）

AMT = "transfer.amount"
EVO_MODELS = {"evolving_altruism": "evo", "evolving_altruism_partner_obs": "obs"}
COLORS.update({"evo_1": "#6a4ce2", "evo_0": "#9c9c9c", "obs_1": "#6a4ce2", "obs_0": "#9c9c9c",
               "obs_givers": "#6a4ce2", "obs_nongivers": "#00b894"})
MARKERS.update({"evo_1": "D", "evo_0": "o", "obs_1": "D", "obs_0": "o", "obs_givers": "D", "obs_nongivers": "v"})
NAMES.update({"evo_1": "譲渡量 1", "evo_0": "譲渡量 0（中立）", "obs_1": "譲渡量 1", "obs_0": "譲渡量 0（中立）",
              "obs_givers": "譲渡が残った試行", "obs_nongivers": "譲渡が消えた試行"})
GIVE_OBS = {"food": "周囲の餌", "other": "周囲の他個体", "other_ever_gave": "相手が渡したことがある",
            "self_starving": "自分が飢餓", "other_starving": "相手が飢餓"}
GIVING_RUN = 0.02   # 評価区間の譲渡率がこれより大きい試行を「譲渡が残った試行」とする


def load_evo() -> dict[str, Results]:
    out = {}
    for m in EVO_MODELS:
        try:
            out[m] = load_results(f"{PREFIX}{m}_{BOARD}")
        except FileNotFoundError:
            print(f"（{m} の結果はまだありません）")
    return out


def evo_runs_table(evo: dict[str, Results]) -> pd.DataFrame:
    frames = []
    for m, r in evo.items():
        d = r.runs.copy()
        d["model"] = m
        d["label"] = [f"{EVO_MODELS[m]}_{int(a)}" for a in d[AMT]]
        d["lifespan"] = d["population_mean"] / d["births_mean"].where(d["births_mean"] > 0)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def give_weights(r: Results, amount: float, dts=None) -> pd.DataFrame:
    """最後の記録での、譲渡の重み（入力ごとに -1 / 0 / +1 の個体の割合）を、全滅しなかった試行で平均したもの。"""
    ts = r.timeseries
    last = ts.sort_values("step").groupby(["condition_id", "run_id"]).tail(1)
    cond = r.runs.groupby("condition_id")[[DT, AMT]].first()
    last = last.drop(columns=[c for c in (DT, AMT) if c in last]).join(cond, on="condition_id")
    last = last[(last[AMT] == amount) & (last["population"] > 0)]
    if dts is not None:
        last = last[last[DT].isin(dts)]
    rows = []
    for obs, name in GIVE_OBS.items():
        cols = [f"w_give_{obs}_{v}" for v in ("m1", "z", "p1")]
        if cols[0] not in last:
            continue
        g = last.groupby(DT)[cols].mean()
        g.columns = ["−1", "0", "+1"]
        g["入力"] = name
        rows.append(g.reset_index())
    out = pd.concat(rows, ignore_index=True)
    out["入力"] = pd.Categorical(out["入力"], categories=list(GIVE_OBS.values()), ordered=True)
    return out.set_index(["入力", DT]).sort_index()


def top_give_rules(r: Results, dt: float, amount: float = 1.0, giving_only: bool = True, top: int = 5) -> pd.DataFrame:
    """最後の記録の遺伝子型から、譲渡の行（重み行列の最後の行）の組み合わせごとの個体の割合。

    giving_only: 評価区間の譲渡率が GIVING_RUN より大きい試行だけを数える。
    遺伝子型の文字列は重みを行順に並べたもので、-1/0/+1 を '-'/'0'/'+' で書く。最後の行が譲渡。
    """
    R = r.runs
    obs = list(r.config["observations"])
    cid = int(R[(R[DT] == dt) & (R[AMT] == amount)]["condition_id"].iloc[0])
    runs = R[(R["condition_id"] == cid) & ~R["is_extinct"].astype(bool)]
    if giving_only:
        runs = runs[runs["altruism_rate_mean"] > GIVING_RUN]
    counts: dict[str, int] = {}
    for run in runs["run_id"]:
        g = load_maps(r, cid, int(run)).genotypes
        g = g[g["step"] == g["step"].max()]
        for gt, c in zip(g["genotype"], g["count"]):
            row = str(gt)[-len(obs):]
            counts[row] = counts.get(row, 0) + int(c)
    total = sum(counts.values())
    out = pd.DataFrame([{"規則": k, "割合": v / total} for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:top]])
    for i, o in enumerate(obs):
        out[GIVE_OBS.get(o, o)] = out["規則"].str[i].map({"-": -1, "0": 0, "+": 1})
    out.attrs["n_runs"] = len(runs)
    return out


# --------------------------------------------------------------------------- 診断: 旧プロジェクトとの違い（diag_mixed_*）

DIAG_VARIANTS = {
    "parity_oldfood": "mod × 旧の餌（旧プロジェクトと同じ）",
    "parity_newfood": "mod × 新の餌",
    "step_oldfood": "step関数 × 旧の餌",
    "step_newfood": "step関数 × 新の餌（本番と同じ）",
}


def diag_outcomes(step_share: int = 5000) -> pd.DataFrame:
    """diag_mixed_* の各試行について、最後に残った型と、step_share ステップでの利他の割合。"""
    rows = []
    for v, name in DIAG_VARIANTS.items():
        r = load_results(f"diag_mixed_{v}")
        ts = r.timeseries.sort_values("step")
        for (c, run), g in ts.groupby(["condition_id", "run_id"]):
            last = g.iloc[-1]
            if last["population"] == 0:
                o = "全滅"
            elif last["non_population"] == 0:
                o = "利他が残った"
            elif last["alt_population"] == 0:
                o = "利己が残った"
            else:
                o = "共存したまま"
            early = g[g["step"] == step_share]
            share = (early["alt_population"] / early["population"]).iloc[0] if len(early) and early["population"].iloc[0] > 0 else np.nan
            rows.append({"variant": v, "条件": name, DT: last[DT], "run_id": run, "結果": o, "early_alt_share": share})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 飢餓状態の行方（starv_*）

def starvation_table() -> pd.DataFrame:
    """starv_{no_altruism,all_altruists}_10 の試行ごとの表。全滅した試行は除く。

    評価区間（10 万ステップ）の数を、個体 1 体・1 万ステップあたりに直した値も付ける（人口の違いをならすため）。
    死亡 / 個体 = エピソード / 個体 × エピソードが死亡で終わる割合 と分解できる。
    """
    frames = []
    for m in NO_ALL:
        r = load_results(f"starv_{m}_10")
        d = r.runs.copy()
        d["label"] = m
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d = d[~d["is_extinct"].astype(bool)].copy()
    steps = d["steps_done"] - (int(load_results("starv_no_altruism_10").config["simulation"]["eval_start_step"]) - 1)
    agent_steps = d["population_mean"] * steps / 1e4      # 1 万個体ステップ単位
    d["eps_per"] = d["starv_eps"] / agent_steps
    d["birth_eps_per"] = d["starv_birth_eps"] / agent_steps
    d["fall_eps_per"] = (d["starv_eps"] - d["starv_birth_eps"]) / agent_steps
    d["deaths_per"] = d["starv_died"] / agent_steps
    d["rescued_per"] = d["starv_rescued"] / agent_steps
    d["p_death"] = d["starv_died"] / d["starv_eps"]
    d["p_death_birth"] = d["starv_birth_died"] / d["starv_birth_eps"].where(d["starv_birth_eps"] > 0)
    fall = d["starv_eps"] - d["starv_birth_eps"]
    d["p_death_fall"] = (d["starv_died"] - d["starv_birth_died"]) / fall.where(fall > 0)
    d["rescued_share"] = d["starv_rescued"] / d["starv_eps"]
    d["recv_share"] = d["starv_recv_any"] / d["starv_eps"]
    # 渡した量。transfer_given は 962dcde の後に追加したので、無い結果ではエピソード中に受け取った量で代える
    # （all の譲渡は飢餓の相手にだけ行くので、評価区間の境目を除いて同じ量になる）
    given = d["transfer_given_mean"] if "transfer_given_mean" in d else d["starv_recv_energy"] / steps
    d["given_per_food"] = given / d["food_eaten_mean"]
    d["lifespan"] = d["population_mean"] / d["births_mean"]
    d["deaths_birth_per"] = d["starv_birth_died"] / agent_steps       # 生まれてから一度も飢餓を抜けずに死んだ
    d["deaths_fall_per"] = (d["starv_died"] - d["starv_birth_died"]) / agent_steps
    if "starv_life_rescued" in d:
        d["life_rescued_per"] = d["starv_life_rescued"] / agent_steps
        d["life_rescued_share"] = d["starv_life_rescued"] / d["starv_life_cloned"].where(d["starv_life_cloned"] > 0)
    return d


# --------------------------------------------------------------------------- 旧プロジェクトの mixed と今回の mixed の比較

OLD_MIX = Path(__file__).resolve().parents[2] / "project" / "data" / "exp_mix_grid_search"
RULE_COLORS = {"old_project": "#191919", "parity": "#f47230", "step": "#257de0"}


def _outcome(pop, alt, non):
    if pop == 0:
        return "全滅"
    if non == 0:
        return "利他が残った"
    if alt == 0:
        return "利己が残った"
    return "共存したまま"


def old_vs_new_mix() -> tuple[pd.DataFrame, pd.DataFrame]:
    """旧プロジェクト（exp_mix, 5:5）と今回の本番（mixed 5:5, 10×10）の、試行ごとの結果と利他の割合の時系列。

    戻り値: (outcomes, timeseries)。source は "old_project" / "new"。
    timeseries の alt_share は生き残っている試行だけで計算する。
    """
    o_raw = pd.read_csv(OLD_MIX / "raw_data.csv")
    o_out = pd.DataFrame({
        "source": "old_project", DT: o_raw["death_threshold"], "run_id": o_raw["run_id"],
        "結果": [_outcome(0 if e else 1, 0 if a else 1, 0 if n else 1)
                 for e, a, n in zip(o_raw["is_extinct"], o_raw["is_altruist_extinct"], o_raw["is_non_altruist_extinct"])],
    })
    o_ts = pd.read_csv(OLD_MIX / "time_series_data.csv")
    o_ts = pd.DataFrame({"source": "old_project", DT: o_ts["death_threshold"], "run_id": o_ts["run_id"],
                         "step": o_ts["step"], "population": o_ts["population"],
                         "alt_population": o_ts["altruist_population"]})
    # 旧の時系列は 5,000 ステップから。初期（step 0）は 5:5
    o_ts = pd.concat([o_ts, o_ts.groupby([DT, "run_id"]).first().reset_index().assign(step=0, population=20,
                                                                                     alt_population=10)])

    r = load_results(PREFIX + "mixed_altruists_10")
    cond = r.runs.groupby("condition_id")["altruism.initial_altruists"].first()
    ts = r.timeseries[r.timeseries["condition_id"].map(cond) == 10]
    last = ts.sort_values("step").groupby(["condition_id", "run_id"]).tail(1)
    n_out = pd.DataFrame({"source": "new", DT: last[DT].values, "run_id": last["run_id"].values,
                          "結果": [_outcome(p, a, n) for p, a, n in
                                   zip(last["population"], last["alt_population"], last["non_population"])]})
    n_ts = ts.assign(source="new")[["source", DT, "run_id", "step", "population", "alt_population"]]
    n_ts = n_ts.assign(step=n_ts["step"].where(n_ts["step"] != 1, 0))

    out = pd.concat([o_out, n_out], ignore_index=True)
    tsall = pd.concat([o_ts, n_ts], ignore_index=True)
    tsall = tsall[tsall["population"] > 0]
    tsall = tsall.assign(alt_share=tsall["alt_population"] / tsall["population"])
    return out, tsall


def _wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def plot_old_vs_new_mix(out: pd.DataFrame, tsall: pd.DataFrame, diag: pd.DataFrame,
                        dt_ts: float = -0.5, until: int = 100_000):
    """3 枚組の図。
    (a) 旧プロジェクトと今回の本番で、利他が残った試行の割合（死亡閾値 −5〜−0.5、95% Wilson 区間）
    (b) 診断実験: 行動の決め方 × 餌の 4 通りで、利他が残った試行の割合
    (c) 死亡閾値 dt_ts での、利他個体の割合の推移（生き残った試行の平均）
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1.1, 1.2, 1.1]})
    names = {"old_project": "旧プロジェクト（mod、10 試行）", "new": "今回の本番（step関数、30 試行）"}

    ax = axes[0]
    for src, mk in (("old_project", "o"), ("new", "s")):
        g = out[(out["source"] == src) & (out[DT] >= -5)]
        s = g.groupby(DT)["結果"].agg(k=lambda x: (x == "利他が残った").sum(), n="size").reset_index()
        s["p"] = s["k"] / s["n"]
        lo, hi = zip(*[_wilson(k, n) for k, n in zip(s["k"], s["n"])])
        ax.errorbar(s[DT], s["p"], yerr=[s["p"] - np.array(lo), np.array(hi) - s["p"]], marker=mk, capsize=2,
                    color=RULE_COLORS["parity" if src == "old_project" else "step"], label=names[src])
    ax.set_xlabel("死亡閾値")
    ax.set_ylabel("利他が残った試行の割合")
    ax.set_ylim(-0.03, 1)
    ax.set_title("(a) 旧プロジェクト と 今回（mixed 5:5）")
    ax.legend(loc="upper left")

    ax = axes[1]
    dts = sorted(diag[DT].unique())
    variants = [("parity_oldfood", "parity", "//", "mod × 旧の餌"), ("parity_newfood", "parity", "", "mod × 新の餌"),
                ("step_oldfood", "step", "//", "step関数 × 旧の餌"), ("step_newfood", "step", "", "step関数 × 新の餌")]
    w = 0.2
    for i, (v, rule, hatch, lab) in enumerate(variants):
        g = diag[diag["variant"] == v]
        k = [((g[DT] == dt) & (g["結果"] == "利他が残った")).sum() for dt in dts]
        n = [(g[DT] == dt).sum() for dt in dts]
        x = np.arange(len(dts)) + (i - 1.5) * w
        ax.bar(x, np.array(k) / np.array(n), width=w - 0.02, color=RULE_COLORS[rule] if not hatch else "white",
               edgecolor=RULE_COLORS[rule], hatch=hatch, linewidth=1.2, label=lab)
        for xi, ki, ni in zip(x, k, n):
            ax.text(xi, ki / ni + 0.01, str(ki), ha="center", va="bottom", fontsize=7, color="#444444")
    ax.set_xticks(np.arange(len(dts)), [f"{d:g}" for d in dts])
    ax.set_xlabel("死亡閾値")
    ax.set_ylim(0, 0.6)
    ax.set_title("(b) 原因の切り分け（各 20 試行、数字は試行数）")
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[2]
    curves = [("old_project", None, "旧プロジェクト（mod）", "parity", "--"),
              ("diag", "parity_newfood", "mod × 新の餌（診断）", "parity", "-"),
              ("diag", "step_newfood", "step関数 × 新の餌（診断）", "step", "-"),
              ("new", None, "今回の本番（step関数）", "step", ":")]
    dts_all = tsall
    for src, v, lab, rule, ls in curves:
        if src == "diag":
            r = load_results(f"diag_mixed_{v}")
            t = r.timeseries
            t = t[(t[DT] == dt_ts) & (t["population"] > 0) & (t["step"] <= until)]
            t = t.assign(step=t["step"].where(t["step"] != 1, 0), alt_share=t["alt_population"] / t["population"])
        else:
            t = dts_all[(dts_all["source"] == src) & (dts_all[DT] == dt_ts) & (dts_all["step"] <= until)]
        m = t.groupby("step")["alt_share"].mean()
        ax.plot(m.index / 1e3, m.values, color=RULE_COLORS[rule], ls=ls, label=lab)
    ax.axhline(0.5, color="#888888", lw=1, ls=":")
    ax.set_ylim(0, 1)
    ax.set_xlabel("ステップ（千）")
    ax.set_ylabel("利他個体の割合（生存試行の平均）")
    ax.set_title(f"(c) 利他の割合の推移（死亡閾値 {dt_ts:g}）")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_fixation_bars(ft: pd.DataFrame):
    """mixed: 初期比率ごとに 1 枚。棒 = 利他が全体を占めた試行の割合（どちらかが全体を占めた試行のうち）。
    点線 = 中立の基準（初期の割合）。棒の上の数字 = 利他が全体を占めた試行数 / どちらかが全体を占めた試行数。"""
    labels = _order(ft["label"])
    fig, axes = plt.subplots(1, len(labels), figsize=(5.0 * len(labels), 3.4), sharey=True, squeeze=False)
    for ax, lab in zip(axes[0], labels):
        g = ft[ft["label"] == lab].sort_values(DT)
        x = np.arange(len(g))
        ax.bar(x, g["alt_fixed_frac"].fillna(0), width=0.7, color=COLORS[lab])
        p0 = float(g["initial_share"].iloc[0])
        ax.axhline(p0, color="#555555", lw=1.2, ls=":")
        ax.text(len(g) - 0.5, p0 + 0.02, f"中立 {p0:g}", ha="right", va="bottom", fontsize=8, color="#555555")
        for xi, (_, r) in zip(x, g.iterrows()):
            decided = int(r["alt_fixed"] + r["non_fixed"])
            ax.text(xi, (r["alt_fixed_frac"] if decided else 0) + 0.015, f"{int(r['alt_fixed'])}/{decided}",
                    ha="center", va="bottom", fontsize=6.5, color="#444444")
        ax.set_xticks(x, [f"{d:g}" for d in g[DT]], rotation=45)
        ax.set_xlabel("死亡閾値")
        ax.set_title(NAMES.get(lab, lab))
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("利他が全体を占めた\n試行の割合")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- 盤面の大きさの比較（10×10 と 20×20）

BOARDS = (10, 20)
BOARD_NAMES = {10: "10×10", 20: "20×20"}


def load_board(models, board: int) -> dict[str, Results]:
    """盤面 board の結果（thesis_final_dt_<model>_<board>）。"""
    return {m: load_results(f"{PREFIX}{m}_{board}") for m in models}


def board_runs_table(models=NO_ALL) -> pd.DataFrame:
    """no / all などの runs_table を 2 つの盤面で縦につなげたもの。
    pop_per_100: 人口を 100 マス（10×10）あたりに直した値（20×20 では 4 で割る）。"""
    frames = []
    for b in BOARDS:
        d = runs_table(load_board(models, b))
        d["board"] = b
        d["pop_per_100"] = d["population_mean"] * 100 / b ** 2
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def board_evo_table() -> pd.DataFrame:
    frames = []
    for b in BOARDS:
        d = evo_runs_table(load_board(EVO_MODELS, b))
        d["board"] = b
        d["pop_per_100"] = d["population_mean"] * 100 / b ** 2
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def summarize_boards(df: pd.DataFrame, cols: list[str], alive_only: bool = True) -> pd.DataFrame:
    return pd.concat([summarize(g, cols, alive_only).assign(board=b) for b, g in df.groupby("board")],
                     ignore_index=True)


def plot_metric_boards(axes_row, summ: pd.DataFrame, col: str, ylabel: str, labels=None, ci: bool = True):
    """plot_metric と同じ並び。10×10 は実線と塗りつぶしの印、20×20 は破線と白抜きの印。"""
    labels = _order(summ["label"]) if labels is None else labels
    for lab in labels:
        for b in BOARDS:
            s = summ[(summ["label"] == lab) & (summ["board"] == b)].sort_values(DT)
            for ax, mask in ((axes_row[0], s[DT] <= -5), (axes_row[1], s[DT] > -5)):
                e = s[mask]
                ax.errorbar(e[DT], e[col], yerr=e[col + "_ci"] if ci and col + "_ci" in e else None,
                            color=COLORS[lab], marker=MARKERS[lab], capsize=2, ls="-" if b == 10 else "--",
                            mfc=COLORS[lab] if b == 10 else "white", label=f"{NAMES[lab]}・{BOARD_NAMES[b]}")
    axes_row[0].set_ylabel(ylabel)


def board_compare(df: pd.DataFrame, col: str, a: str, b: str) -> pd.DataFrame:
    """盤面ごとに compare（a 対 b）をして横に並べた表。"""
    return pd.concat({BOARD_NAMES[k]: compare(g, col, a, b) for k, g in df.groupby("board")}, axis=1)


def board_fixation_table() -> pd.DataFrame:
    return pd.concat([fixation_table(mixed_final(load_board(["mixed_altruists"], b))).assign(board=b)
                      for b in BOARDS], ignore_index=True)


def plot_fixation_bars_boards(ft: pd.DataFrame):
    """plot_fixation_bars の 2 盤面版。棒の左が 10×10（塗りつぶし）、右が 20×20（斜線）。"""
    labels = _order(ft["label"])
    fig, axes = plt.subplots(1, len(labels), figsize=(5.4 * len(labels), 3.5), sharey=True, squeeze=False)
    w = 0.38
    for ax, lab in zip(axes[0], labels):
        dts = sorted(ft[DT].unique())
        x = np.arange(len(dts))
        for j, b in enumerate(BOARDS):
            g = ft[(ft["label"] == lab) & (ft["board"] == b)].set_index(DT).reindex(dts)
            xs = x + (j - 0.5) * w
            ax.bar(xs, g["alt_fixed_frac"].fillna(0), width=w - 0.03, color=COLORS[lab] if b == 10 else "white",
                   edgecolor=COLORS[lab], hatch="" if b == 10 else "////", linewidth=1, label=BOARD_NAMES[b])
            for xi, (_, r) in zip(xs, g.iterrows()):
                ax.text(xi, (r["alt_fixed_frac"] if r["alt_fixed"] + r["non_fixed"] else 0) + 0.015,
                        f"{int(r['alt_fixed'])}", ha="center", va="bottom", fontsize=6.5, color="#444444")
        p0 = float(ft.loc[ft["label"] == lab, "initial_share"].iloc[0])
        ax.axhline(p0, color="#555555", lw=1.2, ls=":")
        ax.text(len(dts) - 0.5, p0 + 0.02, f"中立 {p0:g}", ha="right", va="bottom", fontsize=8, color="#555555")
        ax.set_xticks(x, [f"{d:g}" for d in dts], rotation=45)
        ax.set_xlabel("死亡閾値")
        ax.set_title(NAMES.get(lab, lab))
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", fontsize=8)
    axes[0][0].set_ylabel("利他が全体を占めた\n試行の割合")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- 旧プロジェクトの mixed のグラフと横に並べる

OUTCOME_ORDER = ["利他が残った", "共存したまま", "利己が残った", "全滅"]
# 利他 = 橙、利己 = 青（no / all の図と同じ色）
OUTCOME_COLORS = {"利他が残った": COLORS["all_altruists"], "共存したまま": "#c9c9c9",
                  "利己が残った": COLORS["no_altruism"], "全滅": "#5f5f5f"}


def mix_outcomes(experiment: str) -> pd.DataFrame:
    """mixed の実験の各試行の、最後の記録での結果（利他が残った / 利己が残った / 共存したまま / 全滅）。"""
    r = load_results(experiment)
    last = r.timeseries.sort_values("step").groupby(["condition_id", "run_id"]).tail(1)
    return pd.DataFrame({DT: last[DT].values, "run_id": last["run_id"].values,
                         "結果": [_outcome(p, a, n) for p, a, n in
                                  zip(last["population"], last["alt_population"], last["non_population"])]})


def old_mix_outcomes() -> pd.DataFrame:
    out, _ = old_vs_new_mix()
    return out[out["source"] == "old_project"].drop(columns="source")


def plot_outcome_bars(ax, out: pd.DataFrame, title: str):
    """旧プロジェクト（analysis_exp_mix.ipynb）と同じ形の図: 閾値ごとの試行の結果の内訳（%、棒の中の数字は試行数）。"""
    tab = out.groupby(DT)["結果"].value_counts().unstack(fill_value=0).reindex(columns=OUTCOME_ORDER, fill_value=0)
    tab = tab.sort_index()
    share = tab.div(tab.sum(axis=1), axis=0) * 100
    x = np.arange(len(tab))
    bottom = np.zeros(len(tab))
    for o in OUTCOME_ORDER:
        ax.bar(x, share[o], bottom=bottom, width=0.72, color=OUTCOME_COLORS[o], label=o,
               edgecolor="white", linewidth=1)
        for xi, b, h, k in zip(x, bottom, share[o], tab[o]):
            if k and h >= 5:   # 細すぎる区切りには数字を書かない（下の表で数を確かめる）
                ax.text(xi, b + h / 2, str(k), ha="center", va="center", fontsize=8,
                        color="white" if o != "共存したまま" else "#191919")
        bottom += share[o].values
    ax.set_xticks(x, [f"{d:g}" for d in tab.index])
    ax.set_xlabel("死亡閾値")
    ax.set_ylim(0, 100)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)


def plot_old_new_outcomes(new: pd.DataFrame, new_title: str, dt_min: float = -5):
    """左: 旧プロジェクトの exp_mix、右: 今回の mixed（同じ餌の出方のもの）。死亡閾値 dt_min 以上（厳しい側）だけ描く。"""
    old = old_mix_outcomes()
    old = old[old[DT] >= dt_min]
    new = new[new[DT] >= dt_min]
    n_old = int(old.groupby(DT).size().max())
    n_new = int(new.groupby(DT).size().max())
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    plot_outcome_bars(axes[0], old, f"旧プロジェクト（mod、各 {n_old} 試行）")
    plot_outcome_bars(axes[1], new, f"{new_title}（各 {n_new} 試行）")
    axes[0].set_ylabel("試行の割合（%）")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig
