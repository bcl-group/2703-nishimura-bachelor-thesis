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
# 旧 exp_v4_4.json と同じ条件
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
| `timeseries.csv` | `record_every` ステップごとの個体数・利他率・行動割合 |
| `genotypes.csv` | `record_genotypes: true` のときだけ |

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

## モデル一覧（旧バージョンとの対応）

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

`scripts/compare_with_old.py` で、旧 `project/` の実装と統計的に一致することを確かめた。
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
tests/             単体・不変条件・再現性・通し実行・（slow）旧コード比較
```
