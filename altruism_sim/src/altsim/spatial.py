"""密度マップ（maps/*.npz）の空間統計。「集団で移動して餌との遭遇率を上げているか」を調べる。

記録 1 回（1 枚のマップ）ごとに計算してから、評価区間で平均する（時間平均したマップからは計算しない。
動き回る群れは時間平均するとならされて偏りが消えるため）。

人口マップ = 記録ステップの終了時の個体の位置（移動・死亡・分裂の後）。9 近傍（トーラス）の個体数の和 S を使う。

  pop_vmr   【偏りの主な指標】 var(S) / mean(S)。個体を一様ランダムに置くと約 1（正確には 1 - 9/マス数:
            10x10 で 0.91、20x20 で 0.98）。1 より大きいほど固まっている。個体数が変わっても基準が変わらない
  pop_vmr_rel  pop_vmr / (1 - 9/マス数)。ランダム配置の基準で割った値で、盤面の大きさによらず約 1 が基準になる。
            10x10 と 20x20 を比べるときはこちらを使う
  pop_cv    補助。sd(S) / mean(S)。ランダム配置でも個体数が多いほど小さくなるので、個体数の違う集団の比較には向かない
  pop_mean  人口密度（S/9）の盤面平均

餌は 2 種類のマップで計算する:
  _pre の付く指標: 同じステップの「食べる前」の餌（food_pre_sum）。移動後の人口マップと組み合わせると、
                   「食べに来た場所に餌があったか」を表す。古い結果（food_pre_sum が無い）では NaN
  _pre の無い指標: ステップ終了時の餌（food_sum、食べた後・新しい餌が湧いた後）。個体が居るマスは食べた分だけ
                   減っているので、相関は負の方向に偏る（次のステップで個体が見る状態）
  corr_pop_food[_pre]        マス単位の人口密度と餌密度のピアソン相関
  food_exposure_ratio[_pre]  個体の居る場所の餌密度（個体数で重み付け）/ 盤面全体の餌密度。> 1 なら餌の多い所に居る
  food_mean, food_cv         ステップ終了時の餌密度の盤面平均・変動係数
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .results import Maps, Results, load_maps

NEIGHBORHOOD = 9


def random_vmr(n_cells: int) -> float:
    """個体を一様ランダムに置いたときの pop_vmr の期待値（9 近傍の個体数は二項分布 Bin(N, 9/マス数)）。"""
    return 1.0 - NEIGHBORHOOD / n_cells


def _food_relation(p: np.ndarray, f: np.ndarray, suffix: str) -> dict:
    """人口マップ p と餌マップ f（平らにしたもの）の相関と exposure ratio。"""
    nan = math.nan
    pv, fv, fm = p.var(), f.var(), f.mean()
    return {
        f"corr_pop_food{suffix}": float(np.corrcoef(p, f)[0, 1]) if pv > 0 and fv > 0 else nan,
        f"food_exposure_ratio{suffix}": float((p * f).sum() / p.sum() / fm) if p.sum() > 0 and fm > 0 else nan,
    }


def frame_stats(pop_sum: np.ndarray, food_sum: np.ndarray, food_pre_sum: np.ndarray | None = None) -> dict:
    """1 回の記録の統計。引数は 9 近傍の和のマップ（同じ形）。"""
    s = pop_sum.astype(float).ravel()
    f = food_sum.astype(float).ravel()
    nan = math.nan
    sm, sv = s.mean(), s.var()
    fm, fv = f.mean(), f.var()
    out = {
        "pop_mean": sm / NEIGHBORHOOD,
        "pop_vmr": sv / sm if sm > 0 else nan,
        "pop_vmr_rel": sv / sm / random_vmr(s.size) if sm > 0 else nan,
        "pop_cv": math.sqrt(sv) / sm if sm > 0 else nan,
        "food_mean": fm / NEIGHBORHOOD,
        "food_cv": math.sqrt(fv) / fm if fm > 0 else nan,
    }
    out.update(_food_relation(s, f, ""))
    if food_pre_sum is not None:
        out.update(_food_relation(s, food_pre_sum.astype(float).ravel(), "_pre"))
    else:
        out.update({"corr_pop_food_pre": nan, "food_exposure_ratio_pre": nan})
    return out


def _relation_many(S: np.ndarray, F: np.ndarray, suffix: str) -> dict:
    """_food_relation を記録 T 枚分まとめて計算する（S, F は [T, マス数]）。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        sc = S - S.mean(1, keepdims=True)
        fc = F - F.mean(1, keepdims=True)
        denom = np.sqrt((sc ** 2).sum(1) * (fc ** 2).sum(1))
        corr = np.where(denom > 0, (sc * fc).sum(1) / np.where(denom > 0, denom, 1), np.nan)
        ssum, fm = S.sum(1), F.mean(1)
        ok = (ssum > 0) & (fm > 0)
        expo = np.where(ok, (S * F).sum(1) / np.where(ok, ssum * fm, 1), np.nan)
    return {f"corr_pop_food{suffix}": corr, f"food_exposure_ratio{suffix}": expo}


def map_stats(maps: Maps) -> pd.DataFrame:
    """記録ごとの空間統計（1 行 = 1 記録）。frame_stats と同じ値を、全記録まとめて計算する。"""
    T = len(maps.steps)
    S = maps.pop_sum.reshape(T, -1).astype(float)
    F = maps.food_sum.reshape(T, -1).astype(float)
    n_cells = S.shape[1] if T else 1
    with np.errstate(invalid="ignore", divide="ignore"):
        sm, sv = S.mean(1), S.var(1)
        fm, fv = F.mean(1), F.var(1)
        pos = sm > 0
        cols = {
            "step": maps.steps.astype(int),
            "pop_mean": sm / NEIGHBORHOOD,
            "pop_vmr": np.where(pos, sv / np.where(pos, sm, 1), np.nan),
            "pop_vmr_rel": np.where(pos, sv / np.where(pos, sm, 1), np.nan) / random_vmr(n_cells),
            "pop_cv": np.where(pos, np.sqrt(sv) / np.where(pos, sm, 1), np.nan),
            "food_mean": fm / NEIGHBORHOOD,
            "food_cv": np.where(fm > 0, np.sqrt(fv) / np.where(fm > 0, fm, 1), np.nan),
        }
    cols.update(_relation_many(S, F, ""))
    if maps.food_pre_sum is not None:
        cols.update(_relation_many(S, maps.food_pre_sum.reshape(T, -1).astype(float), "_pre"))
    else:
        cols.update({"corr_pop_food_pre": np.full(T, np.nan), "food_exposure_ratio_pre": np.full(T, np.nan)})
    return pd.DataFrame(cols)


STAT_COLS = ["pop_vmr", "pop_vmr_rel", "pop_cv", "corr_pop_food_pre", "food_exposure_ratio_pre",
             "corr_pop_food", "food_exposure_ratio", "food_cv"]


def run_level_spatial(r: Results, *, eval_start: int | None = None) -> pd.DataFrame:
    """runs.csv の各試行に、評価区間（既定は eval_start_step 以降）の空間統計の平均を付けた表。

    マップが無い試行（record_maps: false）や全滅した試行は NaN になる。
    """
    start = int(eval_start if eval_start is not None else r.config["simulation"]["eval_start_step"])
    out = []
    for _, row in r.runs.iterrows():
        vals = {f"{c}_mean": math.nan for c in STAT_COLS}
        try:
            m = load_maps(r, int(row["condition_id"]), int(row["run_id"]))
        except FileNotFoundError:
            m = None
        if m is not None and not bool(row["is_extinct"]):
            st = map_stats(m)
            st = st[st["step"] >= start]
            for c in STAT_COLS:
                vals[f"{c}_mean"] = st[c].mean()
        out.append(vals)
    return pd.concat([r.runs.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def spatial_timeseries(r: Results, condition_id: int) -> pd.DataFrame:
    """1 条件の全試行について、記録ごとの空間統計（列 run_id を付けて縦に並べる）。"""
    frames = []
    for run_id in sorted(r.runs.loc[r.runs["condition_id"] == condition_id, "run_id"]):
        try:
            st = map_stats(load_maps(r, condition_id, int(run_id)))
        except FileNotFoundError:
            continue
        st.insert(0, "run_id", int(run_id))
        frames.append(st)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
