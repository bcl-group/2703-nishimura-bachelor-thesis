# altruism_sim

「血縁情報」や「相手からの見返りを期待できる情報」を持たないエージェント集団で、
環境条件によって自己犠牲的な利他行動が進化・維持されるかを調べるシミュレーション。

旧 `project/` はバージョンごとにファイルを丸ごとコピーしていた。この環境では、
**処理の順序は 1 か所（`src/altsim/model.py`）だけに書き、違いは設定ファイルと部品で表す**。

## セットアップ

```bash
cd altruism_sim
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                 # 速いテスト（数秒）
pytest -m slow         # 旧 project/ との統計的な比較（約 2 分）
```

## 実行

```bash
# 旧 exp_v4_4.json と同じ環境条件（行動決定は step 方式なので旧結果とは一致しない）
python scripts/run.py configs/experiments/evolving_altruism_death_threshold.yaml

# 一部だけ変えて試す（ファイルを増やさない）
python scripts/run.py configs/experiments/evolving_altruism_death_threshold.yaml \
    --set simulation.total_steps=20000 --set simulation.eval_start_step=10001 \
    --set transfer.cap=available --set experiment_name=evolving_altruism_capped

# 最終的な設定と条件の一覧だけ確認する
python scripts/run.py configs/experiments/mixed_altruists_death_threshold.yaml --dry-run
```

結果は `results/<experiment_name>/<日時>/` に保存される。

| ファイル | 内容 |
|---|---|
| `config_resolved.yaml` | 重ね合わせた後の設定。これを実験ファイルとして渡せば同じ実験を再実行できる |
| `meta.json` | git commit、未コミットの変更があるか、実行時間、コマンド |
| `runs.csv` | 1 行 = 1 条件 × 1 試行 |
| `summary.csv` | 1 行 = 1 条件。全滅しなかった試行の平均、試行間の標準偏差、生存率 |
| `timeseries.csv` | step 1 と `record_every` ステップごと。区間の集計（利他率 `altruism_rate`・譲渡の意思率 `intent_rate`・行動割合）と、記録時点の値（個体数・重みの周辺頻度 `w_<出力>_<観測>_<m1\|z\|p1>`） |
| `genotypes.csv` | `record_genotypes: true` のときだけ（大きくなる） |
| `maps/c<条件>_r<試行>.npz` | `record_maps: true` のときだけ。記録ステップの 9 近傍（トーラス）の和: 人口 `pop_sum`（ステップ終了時）、餌 `food_sum`（ステップ終了時＝食べた後）と `food_pre_sum`（同じステップの開始時＝食べる前）。遺伝子型の頻度も入る。`altsim.results.load_maps` で読む |

- `altruism_rate` = 実際に譲渡した個体 / 近傍に相手が居た個体。
- `intent_rate` = 譲渡の意思（trait: 形質 1、gene: 譲渡ビット 1）があった個体 / 近傍に相手が居た個体。
  condition（`starving_pair` など）や譲渡量に関係しないので、`transfer.amount: 0` の中立条件でも測れる。

notebook からは次のように読む。

```python
from altsim.results import load_results, list_results
r = load_results("evolving_altruism_death_threshold")  # 最新の結果
r.summary.plot(x="energy.death_threshold", y="altruism_rate_mean", marker="o")
```

## 設定の仕組み

次の順に重ね、後のものが前のものを上書きする。

```
configs/base.yaml              全ての項目と既定値（唯一の定義場所。各項目の説明もここ）
  ↓ configs/models/<model>.yaml   モデルの仕組み（観測・移動・利他の部品）だけ
  ↓ configs/experiments/<exp>.yaml 実験条件（ステップ数・環境・sweep）
  ↓ --set key=value              その場の上書き
```

- `base.yaml` に無いキーを書くとエラーになる（タイプミスで設定が黙って無視されることがない）。
- 型も検査する。例えば `food.durability: 5.0` はエラーになる。
- `sweep:` に `{ "ドット区切りのキー": [値...] }` を書くと、その直積を全て実行する。どのキーでもスイープできる。

### よくある変更と、触るファイル

| やりたいこと | 方法 |
|---|---|
| 死亡ラインや餌の量など環境を変える | 実験 YAML を書き換えるか `--set` |
| 2 つの要因を同時にスイープ | 実験 YAML の `sweep` にキーを 2 つ書く（`experiments/example_two_factor.yaml`） |
| 既存モデルの一部だけ変えた新モデル | `models/` に数行の YAML を足す（例: evolving_altruism の譲渡に上限を付ける → `transfer: {cap: available}`） |
| 新しい入力（観測）を足す | `components/observations.py` に `@register("名前")` で関数を 1 つ足し、設定の `observations` に加える。重み行列の形は自動で変わる |
| 新しい移動行動を足す | `components/movement.py` に `@register` で 1 つ足し、`movement.actions` に加える |
| 新しい譲渡の条件を足す | `components/altruism.py` の `CONDITIONS` に `@register` で 1 つ足す |
| 1 ステップの処理順序自体を変える | `model.py` の `World.step()`（ここだけ） |

## 行動決定（`network`）

出力ビット = 重み行列 × 観測（0/1）。既定は **3 値重み {-1, 0, 1} + ステップ関数（Σw·x > 0 なら 1）**（2026-12-17 から）。

- 初期の重みは `weight_values` から一様に選ぶ。突然変異では「今の値以外」から一様に選ぶ。
- バイアス項は無いので、入力が全て 0 なら出力は 0。
- 旧コードの方式は `network: {activation: parity, weight_values: [0, 1]}`（Σw·x mod 2）。
  旧 project/ との比較（`compare_with_old.py`、`pytest -m slow`）はこちらで行う。
- 中立的な基準は 0.5 にならない。重みが一様にランダムなら P(Σ>0) = (1 − P(Σ=0)) / 2 で、入力 1〜3 個のとき約 0.33〜0.37。
  基準は `transfer.amount: 0` の中立条件を実際に回して測る。

## 卒論本実験（`configs/experiments/thesis/`）

10×10（初期 20 体）と 20×20（初期 80 体、同じ初期密度）の 2 盤面 × 5 モデル、各 30 試行。合計 18 条件、540 試行。

| ファイル | sweep |
|---|---|
| `no_altruism_{10,20}` / `all_altruists_{10,20}` | なし |
| `mixed_altruists_{10,20}` | 初期の利他:利己 = 3:7, 5:5, 7:3（`altruism.initial_altruists`） |
| `evolving_altruism_{10,20}` / `evolving_altruism_partner_obs_{10,20}` | `transfer.amount: [1.0, 0.0]`（0 は中立条件） |
| `pilot_steps_{10,20}` | 遺伝子が安定するステップ数を決めるためのパイロット（200 万ステップ、5 試行） |

```bash
python scripts/run.py configs/experiments/thesis/pilot_steps_10.yaml    # まずパイロット
python scripts/run.py configs/experiments/thesis/pilot_steps_20.yaml
scripts/run_thesis.sh                                                    # 本実験 10 ファイルを順に
pip install -e ".[analysis]" && python analysis/neutral_comparison.py    # 中立条件との比較
```

### 解析の流れ

1. **固定形質での比較**（`dt_{no_altruism,all_altruists,mixed_altruists}_{10,20}.yaml`、`scripts/run_thesis_dt.sh`）:
   死亡閾値を -125〜-5（20 刻み）と -4.5〜-0.5（1 刻み）で振り、平均人口・平均死亡年齢・生存率を比べる。
   → `analysis/death_threshold_comparison.py`
2. **なぜ有利か**（同じ結果を使う）: まずエネルギー収支で分ける。平衡では
   個体数 × loss ≈ 食べた餌 − 分裂で捨てたエネルギー + 死亡で消えた負のエネルギー なので、
   人口の差は「餌を無駄にしなかった（`food_wasted_share` = 上書きで無駄になった餌の割合）」か「長生きで世代交代が少ない（`births`, `clone_energy_lost`）」に分けられる
   （`dt_budget_board*.png`）。`eat_rate`（1 個体あたり）は平衡でほぼ 供給量/個体数 になるので、採餌の上手さの比較には使わない。
   次に、群れの度合い `neighbor_rate`、
   密度マップから計算する人口の偏り（主な指標は `pop_vmr` = 9 近傍個体数の 分散÷平均、ランダム配置で約 1。
   10×10 と 20×20 を比べるときはランダム配置の基準 1 − 9/マス数 で割った `pop_vmr_rel` を使う。
   `pop_cv` は個体数が多いほど小さくなるので補助）、人口密度と餌密度の相関（`corr_pop_food_pre`）、
   個体の居る場所の餌の多さ（`food_exposure_ratio_pre`）を比べる。`_pre` は同じステップの「食べる前」の餌
   （`food_pre_sum`）で、`_pre` の無いものはステップ終了時（食べた後）の餌（`food_sum`）。計算は `altsim.spatial` で行う。
   → `analysis/spatial_analysis.py --example-threshold -2.5`
   **行動の置き換わり**: 移動の遺伝子では、各試行で avoid_other の割合が 0 付近から約 0.58 へ 1 回だけ急に置き換わる
   （時期は試行ごとにばらばらで、起きない試行もある）。空間の指標はこれに影響されるので、`analysis/sweep_analysis.py` で
   (a) 条件ごとの置き換わった試行の割合（no と all で違わないかを Fisher の正確検定で確認）を出し、
   (b) 試行ごとに置き換わりの時点（onset / complete）を特定して、指標を前と後の期間に分けて比べる。検出は `altsim.sweeps`。
   条件ごとに世代の長さ（1 世代 = 平均個体数 / 出生数 = 平均寿命）と評価区間の世代数も出し、置き換わりを 1 世代あたりでも比べる。
   `analysis/sweep_board_comparison.py`（`--dt` で死亡閾値の実験）は 10×10 と 20×20 を比べ、浮動か選択かを判断する材料を出す:
   浮動なら 1 世代あたりの始まる率は個体数によらず、かかる世代数は個体数に比例して長くなる。
   選択なら率は個体数に比例して高くなり、かかる世代数はあまり変わらない。
3. **利他は進化するか**: evolving_altruism の通常の条件と中立条件（量 0）を比べる。 → `analysis/neutral_comparison.py`
4. **評判のような情報があれば勝てるか**: evolving_altruism_partner_obs で 3 と同じ比較をする。

解析スクリプトはどれも `--root <dir>` で結果の置き場所を変えられる（既定は `results/`）。

中立条件では、`ever_gave`（観測 `other_ever_gave` の元）は量を問わず「相手が居て譲渡の行為をした」で立つ。
そのため partner_obs でも、観測できる情報は譲渡ありの条件と同じになる。

### 本番（10×10）の結果と解説のノートブック

- 本番: `final_dt_{no_altruism,all_altruists,mixed_altruists}_10.yaml`。総ステップ数は確認実験（`conv_*_10.yaml`）から `analysis/convergence_check.py` の規則で決め、`scripts/run_final_dt.sh` が実行する（2026-12-17 の結果は 100 万、評価は最後の 10 万）
- 解析スクリプトは `--prefix thesis_final_dt_ --boards 10` で本番の結果を読む
- 図・解説・考察は `analysis/thesis_results.ipynb`（作図と集計の関数は `analysis/thesis_nb.py`。空間指標は `analysis/cache/` に保存して再利用）。
  開くには europa で `.venv-europa/bin/jupyter notebook analysis/thesis_results.ipynb`（計算機と作業用 PC の使い分けは CLAUDE.md）

## モデル一覧（元にした旧バージョン）

各モデルは旧バージョンの仕組み（観測・移動・利他）を元にしているが、行動決定は `network` の既定（3 値重み + ステップ関数）なので、
旧バージョンと同じ動作ではない。旧と同じ動作にするには `network: {activation: parity, weight_values: [0, 1]}` にする。
偶奇方式の最後のコミットにはタグ `parity-final` を付けてある。

モデル名は「利他行動がどう決まるか」を表す。`no_` / `all_` / `mixed_` は個体の固定形質（`altruism.source: trait`）、
`evolving_altruism*` は重み行列の出力ビットとして進化する（`source: gene`）。
実験ファイルは `configs/experiments/<モデル名>_death_threshold.yaml`。

| モデル（`configs/models/`） | 旧 | 要点 |
|---|---|---|
| `no_altruism` | v1_1 | `altruism.source: trait`, `initial_altruists: 0`（誰も渡さない）。`all_altruists` の対照 |
| `all_altruists` | v2_1 | `source: trait`, `initial_altruists: all`, `condition: starving_pair` |
| `mixed_altruists` | mix | `source: trait`, `initial_altruists: 10`（20 体中）。形質は親から遺伝 |
| `evolving_altruism` | v4_4 | `source: gene`（重み行列の 3 行目）, `avoid_requires_target: true` |
| `evolving_altruism_partner_obs` | （v4_3 を変更） | `evolving_altruism` + 観測 `other_ever_gave`（相手が生まれてから一度でも実際に譲渡したか）。旧 v4_3 の観測は `other_level`（相手の前回の譲渡ビット）だったので `compare_with_old.py` の比較対象外 |
| `evolving_altruism_predators` | （v4_2 を作り直し） | `evolving_altruism` + 捕食者。入力 `predator` を追加、移動 8 種＝近づく/避ける × 餌・他個体・捕食者・ランダム。回避は v4_4 と同じ規則。旧 v4_2 とは別モデルなので `compare_with_old.py` の比較対象外 |

`scripts/compare_with_old.py`（`network` を偶奇方式に固定して実行する）で、旧 `project/` の実装と統計的に一致することを確かめた。
評価区間の平均個体数、譲渡した個体の割合、ランダム移動の割合を Welch の t で比べ、全て |t| ≤ 3 だった。
乱数の引き方が違うので、試行ごとの完全一致はしない。

旧実装で確認したことは次の 3 点。

- 旧 v1_1 / v2_1 / v4_4 / v4_3 / mix の移動は同じ規則。回避行動は、回避対象が周囲に居ないときはランダム移動になる。
- 旧 v4_1 / v4_2 の回避行動には、この「対象が居ないときはランダム」の条件が無い。
- 旧 v4_x の譲渡は条件が「近傍に誰か居る」だけで、上限も無い。そのため譲渡で死亡ラインを割ることがある。

## 旧コードから変えた点・明示した点

- **乱数**: グローバルな `random` / `np.random` は使わず、試行ごとに `SeedSequence` から生成器を作る（`rng.py`）。
  `seed.share_across_conditions: true` のとき、全ての条件で同じシード列を使う（旧コードと同じ挙動）。
- **全滅の扱い**: 旧コードには 0 として平均するスクリプトと NaN にするスクリプトが混在していた。ここでは NaN に統一し、
  `is_extinct` / `extinct_step` / `final_population` を必ず出す。`summary.csv` には `survival_rate` も出す。
- **旧コードで暗黙だった挙動は設定項目にした**: `transfer.cap`（譲渡の上限）、`reproduction.energy_mode`（分裂時のエネルギー）、
  `movement.avoid_requires_target`。モデル用 YAML では旧コードの挙動を再現する値にしてある。

### 未決定（研究上の判断が必要）

旧コードの挙動を既定値にしているが、モデルとして妥当かは検討の余地がある。

1. 譲渡に上限が無い（`transfer.cap: none`）。上限が無いと、譲渡したせいで死ぬことがある。
2. 分裂時に親の余剰エネルギーを捨てる（`reproduction.energy_mode: reset`）。
3. 1 体が同じステップに複数の相手から受け取れる。
4. 譲渡の相手は周囲 3×3 の他個体からランダムに選ぶ（同じセルの個体も含む）。

## ディレクトリ

```
src/altsim/
  config.py        設定の読み込み・重ね合わせ・検証・sweep 展開
  model.py         World と 1 ステップの処理（処理順序はここだけ）
  components/      観測・移動・利他の部品（名前で登録）
  metrics.py       集計（全実験で同じ列名）
  runner.py        並列実行と保存
  results.py       結果の読み込み
  rng.py           試行ごとの乱数
configs/           base.yaml, models/, experiments/
scripts/run.py     実行
scripts/compare_with_old.py  旧 project/ との比較
scripts/run_thesis.sh        卒論本実験を順に実行
scripts/run_thesis_dt.sh     卒論の死亡閾値スイープを順に実行
src/altsim/spatial.py        密度マップの空間統計
analysis/                    解析スクリプト（common.py は共通の部品）
tests/             単体・不変条件・再現性・通し実行・（slow）旧コード比較
```
