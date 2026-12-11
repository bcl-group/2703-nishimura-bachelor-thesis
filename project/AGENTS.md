# プロジェクト概要
卒業研究：「血縁情報」や「相手からの見返りを期待できる情報」を必要としないエージェント集団においても、生存環境の条件によって自己を犠牲にする利他行動は進化・維持されるのか検証する。
手法の詳細は proposed.md を参照（現在は無記入）。

# 構成の基本ルール
実験はバージョン（v1, v1_1, ..., v7, mix）ごとに次の4ファイルが対応する：
- configs/exp_vN.json                  実験設定
- scripts/simu_every_para_up_vN.py     シミュレーション実行スクリプト
- data/exp_vN_grid_search/             グリッドサーチ結果
- notebooks/analysis_exp_vN.ipynb      結果の解析
現在の最新・主に使うバージョン：【要記入：例 v1〜v4】
古いバージョン・あまり使わないバージョン（【要記入：例 v7】）は参照不要。指示がない限り読まない。

# ディレクトリ
- src/          シミュレーション本体（agents/, fields/, factory.py）
- scripts/      実験ごとの実行スクリプト、batch_runner_v6.py、simu_heatmap.py
- configs/      実験設定。default_config.json が基本
- data/         実験結果。直下の csv はまとめ用データ
- notebooks/    解析用ノートブック
- images/       図（for_progress/, history_comparison/, summary_comparison/）
- tests/        pytest のテスト
- project_env/  仮想環境。読まない

# 作業ルール
- data/ のファイルは丸ごと読まず、head や先頭数行で構造を確認する
- notebooks/ の .ipynb は出力が大きいので、必要なときだけ読む
- 環境: source project_env/bin/activate
- テスト: pytest tests/