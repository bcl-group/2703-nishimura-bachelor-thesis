"""行動の置き換わり（selective sweep）の検出と、置き換わりの前後に分けた集計。

パイロット（2026-12-17）では、各試行で avoid_other の割合が 0 付近から約 0.58 へ 1 回だけ急に置き換わり、
その時期は試行ごとにばらばら（起きない試行もある）だった。評価区間の平均で区切ると、評価区間の途中で
置き換わった試行が混ざるので、試行ごとに置き換わりの時点を特定し、前後の期間に分けて指標を計算する。

検出（試行ごと、timeseries.csv の rate_<action>）:
  1. window 記録分（既定 21 = 21000 ステップ）の移動平均 r をとる
  2. plateau = r の 95 パーセンタイル。plateau < min_plateau なら「置き換わりなし」
  3. complete_step = r が high_frac × plateau 以上になり、その後ずっと下回らなくなる最初の記録
     （最後に high を下回った記録の次。最後の記録で下回っているなら置き換わりは完了していない）
  4. onset_step = complete_step より前で、r が low_frac × plateau 以下だった最後の記録（無ければ最初の記録）
  期間: pre = step < onset_step、transition = onset_step 〜 complete_step（集計から除く）、post = step >= complete_step
  n_up_crossings: r が high を下から上に横切った回数。2 以上なら、置き換わりが一度戻った（不安定）ことを示す
  in_progress_at_end: 完了した置き換わりが無いが、最後の移動平均が 0.1 以上（置き換わりの途中で終わった）

世代（add_generations）:
  親は分裂後も生き続けるので「親子の世代」は数えにくい。ここでは 1 世代 = 集団が 1 回入れ替わる時間とし、
  gen_time = 評価区間の 平均個体数 / 1 ステップあたりの出生数 を使う。平衡では出生数 = 死亡数なので、
  これは平均寿命（Little の法則）と同じで、1 系統あたりの複製の間隔（突然変異が入る間隔）でもある。
  births_mean が無い古い結果では death_age_mean（平均死亡年齢）で代用する（gen_time_source に記録）。
  評価区間の gen_time を全期間に当てはめるので、個体数や出生率が時間で大きく変わる試行では近似になる。
  wait_gen     = onset_step / gen_time（置き換わりが始まるまでの世代数）
  duration_gen = (complete_step - onset_step) / gen_time（置き換わりにかかった世代数）
  from_start   = onset が最初の window 記録以内（初期の遺伝子にすでに含まれていた。新しい突然変異ではない）

浮動と選択の見分け方（個体数 N の違う 10x10 と 20x20 を比べる）:
  中立（浮動）: 置き換わりが始まる率は 1 世代あたり突然変異率で N によらない。かかる時間は約 N 世代で N に比例して長くなる
  有利（選択）: 始まる率は N に比例して高くなり、かかる時間は約 ln(N)/s 世代と短く、N にあまりよらない
  sweep_rate_per_gen: 打ち切りを考えた 1 世代あたりの置き換わり率 = 置き換わった試行数 / 観測した世代数の合計
  （置き換わった試行は wait_gen まで、置き換わらなかった試行は最後まで。from_start の試行は除く）
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .results import Results, load_maps
from .spatial import STAT_COLS, map_stats

IN_PROGRESS_LEVEL = 0.1   # 置き換わりが完了していない試行で、最後の移動平均がこれ以上なら「途中」とみなす
DEFAULTS = dict(action="avoid_other", window=21, min_plateau=0.15, high_frac=0.8, low_frac=0.1)


def detect_sweep(ts_run: pd.DataFrame, *, action: str = "avoid_other", window: int = 21,
                 min_plateau: float = 0.15, high_frac: float = 0.8, low_frac: float = 0.1) -> dict:
    """1 試行の時系列（step と rate_<action> の列）から置き換わりの時点を求める。"""
    s = ts_run.sort_values("step").set_index("step")[f"rate_{action}"].astype(float)
    nan = math.nan
    out = {"swept": False, "onset_step": nan, "complete_step": nan, "plateau": nan, "n_up_crossings": 0,
           "in_progress_at_end": False,
           "last_step": int(s.index.max()) if len(s) else nan}
    s = s.dropna()
    if len(s) < window:
        return out
    r = s.rolling(window, center=True, min_periods=window // 2 + 1).mean()
    plateau = float(r.quantile(0.95))
    out["plateau"] = plateau
    # 完了した置き換わりは無いが、最後の時点で割合が上がりつつある（置き換わりの途中で終わった）か
    out["in_progress_at_end"] = bool(r.iloc[-1] >= IN_PROGRESS_LEVEL)
    if plateau < min_plateau:
        return out
    high, low = high_frac * plateau, low_frac * plateau
    above = (r >= high).to_numpy()
    out["n_up_crossings"] = int((above[1:] & ~above[:-1]).sum()) + int(above[0])
    if not above[-1]:
        return out                     # 最後の時点で plateau に達していない（完了していない、または戻った）
    below_idx = np.flatnonzero(~above)
    ci = below_idx[-1] + 1 if len(below_idx) else 0
    steps = r.index.to_numpy()
    complete = int(steps[ci])
    low_idx = np.flatnonzero((r.to_numpy()[:ci] <= low))
    onset = int(steps[low_idx[-1]]) if len(low_idx) else int(steps[0])
    out.update(swept=True, onset_step=onset, complete_step=complete, in_progress_at_end=False)
    return out


def sweep_table(r: Results, **kw) -> pd.DataFrame:
    """全試行の置き換わり。runs.csv の識別列と結合して返す。"""
    if r.timeseries is None:
        raise ValueError("timeseries.csv がありません（record_every > 0 で実行する）")
    opts = {**DEFAULTS, **kw}
    ev = int(r.config["simulation"]["eval_start_step"])
    total = int(r.config["simulation"]["total_steps"])
    rows = []
    for (cid, rid), g in r.timeseries.groupby(["condition_id", "run_id"]):
        d = detect_sweep(g, **opts)
        swept = d["swept"]
        d["condition_id"], d["run_id"] = int(cid), int(rid)
        d["swept_by_eval_start"] = bool(swept and d["complete_step"] <= ev)
        d["swept_by_end"] = bool(swept)
        # 評価区間との関係: before_eval（評価区間の前に完了）/ during_eval（評価区間内に始まる・完了する）/ none
        if not swept:
            d["eval_phase"] = "none"
        elif d["complete_step"] <= ev:
            d["eval_phase"] = "before_eval"
        else:
            d["eval_phase"] = "during_eval"
        d["total_steps"] = total
        rows.append(d)
    sw = pd.DataFrame(rows)
    return r.runs.merge(sw, on=["condition_id", "run_id"], how="left")


TS_COLS = ["population", "neighbor_rate", "eat_rate", "food_eaten", "food_added", "food_overwritten", "births",
           "altruism_rate", "intent_rate", "rate_avoid_other", "rate_random", "rate_approach_food", "rate_approach_other"]


def phase_means(r: Results, sweeps: pd.DataFrame, *, start: int | None = None,
                spatial: bool = True) -> pd.DataFrame:
    """試行ごとに、置き換わりの前（pre）と後（post）の期間に分けた指標の平均。1 行 = 1 試行 × 1 期間。

    start: この step 以降だけを使う（既定: eval_start_step）。0 にすると全期間（最初の記録を除く）。
    置き換わりが無い試行は全期間が pre になる。transition（onset〜complete）は使わない。
    """
    start = int(r.config["simulation"]["eval_start_step"] if start is None else start)
    ts = r.timeseries
    rows = []
    for _, sw in sweeps.iterrows():
        cid, rid = int(sw["condition_id"]), int(sw["run_id"])
        g = ts[(ts["condition_id"] == cid) & (ts["run_id"] == rid)].set_index("step").sort_index()
        g = g[(g.index >= max(start, 2))]
        st = None
        if spatial:
            try:
                st = map_stats(load_maps(r, cid, rid)).set_index("step")
                st = st[st.index >= max(start, 2)]
            except FileNotFoundError:
                st = None
        for phase in ("pre", "post"):
            if sw["swept"]:
                sel = (lambda idx: idx < sw["onset_step"]) if phase == "pre" else (lambda idx: idx >= sw["complete_step"])
            else:
                if phase == "post":
                    continue
                sel = (lambda idx: np.ones(len(idx), bool))
            gm = g[sel(g.index)]
            row = {"condition_id": cid, "run_id": rid, "phase": phase, "n_records": len(gm),
                   "first_step": int(gm.index.min()) if len(gm) else math.nan,
                   "last_step": int(gm.index.max()) if len(gm) else math.nan}
            for c in TS_COLS:
                if c in gm:
                    row[c] = gm[c].mean() if len(gm) else math.nan
            if st is not None:
                sm = st[sel(st.index)]
                for c in STAT_COLS:
                    row[c] = sm[c].mean() if len(sm) else math.nan
            rows.append(row)
    out = pd.DataFrame(rows)
    ident = [c for c in sweeps.columns if c not in out.columns or c in ("condition_id", "run_id")]
    return out.merge(sweeps[ident], on=["condition_id", "run_id"], how="left")


def add_generations(sw: pd.DataFrame, *, eval_start: int, total_steps: int, window_steps: int = 21_000) -> pd.DataFrame:
    """sweep_table の結果に世代の列を足す（説明はモジュールの docstring）。"""
    sw = sw.copy()
    if "births_mean" in sw and sw["births_mean"].notna().any():
        sw["gen_time"] = sw["population_mean"] / sw["births_mean"]
        sw["gen_time_source"] = "population/births"
    else:
        sw["gen_time"] = sw["death_age_mean"]
        sw["gen_time_source"] = "death_age"
    sw.loc[~np.isfinite(sw["gen_time"]) | (sw["gen_time"] <= 0), "gen_time"] = np.nan
    end = sw["extinct_step"].where(sw["is_extinct"].astype(bool), total_steps).astype(float)
    sw["eval_generations"] = (end - eval_start + 1).clip(lower=0) / sw["gen_time"]
    sw["total_generations"] = end / sw["gen_time"]
    sw["wait_gen"] = sw["onset_step"] / sw["gen_time"]
    sw["complete_gen"] = sw["complete_step"] / sw["gen_time"]
    sw["duration_gen"] = (sw["complete_step"] - sw["onset_step"]) / sw["gen_time"]
    sw["from_start"] = sw["swept"].astype(bool) & (sw["onset_step"] <= window_steps)
    # 打ち切りを考えた率の計算用: 観測した世代数（置き換わった試行は onset まで、ほかは最後まで）
    sw["exposure_gen"] = np.where(sw["swept"].astype(bool), sw["wait_gen"], sw["total_generations"])
    return sw


def sweep_rate(sw: pd.DataFrame) -> dict:
    """1 世代あたりの置き換わり率（指数分布の最尤推定、打ち切りあり）と 95% 信頼区間。from_start と全滅を除く。"""
    from scipy.stats import chi2
    g = sw[~sw["from_start"].astype(bool) & ~sw["is_extinct"].astype(bool)]
    g = g[np.isfinite(g["exposure_gen"])]
    k, expo = int(g["swept"].sum()), float(g["exposure_gen"].sum())
    if expo <= 0:
        return {"n_at_risk": len(g), "n_events": k, "exposure_gen": expo, "sweep_rate_per_gen": np.nan,
                "rate_lo": np.nan, "rate_hi": np.nan}
    lo = chi2.ppf(0.025, 2 * k) / 2 / expo if k > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * k + 2) / 2 / expo
    return {"n_at_risk": len(g), "n_events": k, "exposure_gen": expo, "sweep_rate_per_gen": k / expo,
            "rate_lo": lo, "rate_hi": hi}
