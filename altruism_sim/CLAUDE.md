# altruism_sim：計算の実行環境と流れ

## 目的

- 普段の作業（編集・解析・ノートブック）は作業用 PC の **europa** で行う。
- 計算だけを ssh で計算機 **susanoh** に実行させる。

背景にある困りごとは 2 つ:
1. 計算が susanoh の CPU を全コア使うので、susanoh で個人的な作業ができなくなる（画面が固まるなど）。
2. NFS 上で直接実行すると、データの書き込みなどのやり取りに時間がかかる。

## 環境（確認済み）

- Claude Code は europa で動いている。コマンドは europa 上で実行される。
- europa から `ssh nishimura@susanoh` でパスワードなしでログインできる。
- ホーム `/home/hera/nishimura`（= `/mnt/nfs/hera/nishimura`）は NFS で、europa と susanoh で共有されている。
- susanoh のローカルディスクの一時置き場は `/var/tmp/nishimura`。空きは約 170GB で、**30 日使われないファイルは自動削除される**。
- susanoh には tmux がある。論理コアは 16。
- Python 環境は NFS の `altruism_sim/.venv`（susanoh の Python 3.10 で作ったもの）。
  - susanoh ではそのまま使える。
  - europa の python3 は 3.12 なので、この `.venv` は europa では動かない。europa で解析するには、europa 用の環境が別に必要。

## 計算の流れ（scripts/remote/）

1. **コピー**: NFS にあるプログラム（`src` `configs` `scripts` `pyproject.toml`）を、susanoh のローカル `/var/tmp/nishimura/<日時>_<ジョブ名>/code/` にコピーする。
2. **実行**: susanoh 上の tmux（セッション名 = ジョブ ID）の中で、`nice -n 19` を付けて実行する。結果はローカルの `code/results/` に書く。
3. **保存**: 計算が終わったら、作られた `results/<実験名>/<日時>/` を NFS の `altruism_sim/results/<実験名>/<日時>/` に保存する。ジョブのログは `results/logs/<ジョブ ID>.log` に保存する。
4. **確認と削除**: NFS に保存したファイルをチェックサムで比べ、全部一致したら、susanoh のローカルの作業フォルダを削除する。

進み具合と終了は、europa から `scripts/remote/status.sh` で確認する。

### 使い方（europa で、altruism_sim フォルダから）

```bash
# 投入。コマンドはコピー先（altruism_sim と同じ構成）で bash -c で実行され、$PY が Python
scripts/remote/submit.sh <ジョブ名> '$PY scripts/run.py configs/experiments/....yaml'

# 進み具合
scripts/remote/status.sh              # 一覧（susanoh 上のジョブと、最近終わったジョブ）
scripts/remote/status.sh <ジョブ ID>   # そのジョブのログの最後

# 計算中の画面を見る（抜けるときは Ctrl-b d）
ssh -t nishimura@susanoh tmux attach -t <ジョブ ID>
```

- 投入する前に、プログラムの変更をコミットしておく。未コミットの変更があると `submit.sh` は投入しない。
- 結果の `meta.json` の `git_commit` には、投入したときのコミットが記録される。
- 状態（susanoh の `<作業フォルダ>/status`）は `RUNNING` → `SAVING` → `DONE` と進む。途中で失敗したときは `FAILED: 理由` になる。

## 注意

- ④で削除するのは、**susanoh のローカルの一時コピーだけ**。NFS 上のファイルは削除しない。
- ③で保存するときは、前回までの結果を上書きせず、計算ごとに別のフォルダに保存する。
  - 結果のフォルダは `<実験名>/<日時>` なので計算ごとに別になる。
  - NFS に同じ名前のフォルダがすでにあれば、保存せずに失敗にする。
- 計算が失敗したとき、または保存・確認に失敗したときは、ローカルを残す（原因を調べられるように）。
  - 残ったローカルは 30 日で自動削除されるので、必要なら早めに対応する。
- 解析スクリプトとノートブックは、各実験の**最新の**結果フォルダを読む。テストの計算には本番と違う `experiment_name` を付ける（`--set experiment_name=test_...`）。そうしないと、本番の結果より新しい「最新」になってしまう。
- 計算は susanoh で動かす。europa や NFS 上では直接実行しない。
