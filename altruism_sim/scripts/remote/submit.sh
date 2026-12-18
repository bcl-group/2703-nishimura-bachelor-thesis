#!/usr/bin/env bash
# europa から susanoh に計算を投入する（流れは CLAUDE.md を参照）。
#
#   scripts/remote/submit.sh <ジョブ名> '<susanoh で実行するコマンド>'
#
# コマンドは、susanoh のローカルにコピーしたプログラムのフォルダ（altruism_sim と同じ構成）で bash -c で実行する。
# $PY に Python（NFS の .venv）が入っている。例:
#   scripts/remote/submit.sh evo10 '$PY scripts/run.py configs/experiments/thesis/evo_10.yaml'
#   scripts/remote/submit.sh dt10 'for m in no_altruism all_altruists; do $PY scripts/run.py configs/experiments/thesis/final_dt_${m}_10.yaml; done'
#
# 1. NFS のプログラム（src, configs, scripts, pyproject.toml）に未コミットの変更があれば投入しない
# 2. susanoh の /var/tmp/nishimura/<日時>_<ジョブ名>/code/ にプログラムをコピーする
# 3. susanoh の tmux セッション <日時>_<ジョブ名> の中で scripts/remote/job.sh を nice -n 19 で動かす
#    （結果はローカルに書き、終わったら NFS の results/ に保存・確認してからローカルを消す）
# 進み具合: scripts/remote/status.sh
set -euo pipefail

HOST=${ALTSIM_REMOTE_HOST:-nishimura@susanoh}
SCRATCH=${ALTSIM_REMOTE_SCRATCH:-/var/tmp/nishimura}

if [ $# -ne 2 ]; then
  sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi
NAME=$1
CMD=$2
[[ "$NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "ジョブ名は英数字・_・- だけにしてください: $NAME" >&2; exit 2; }

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)          # altruism_sim（NFS）
cd "$ROOT"

# 1. 未コミットの変更の確認
DIRTY=$(git status --porcelain -- src configs scripts pyproject.toml)
if [ -n "$DIRTY" ]; then
  echo "未コミットの変更があるので投入しません（結果がどのコードから作られたか追えなくなるため）:" >&2
  echo "$DIRTY" >&2
  exit 1
fi
COMMIT=$(git rev-parse HEAD)

JOBID="$(date +%Y%m%d-%H%M%S)_${NAME}"
JOBDIR="$SCRATCH/$JOBID"

# 2. コピー（susanoh が NFS から読んでローカルに書く）
ssh -o BatchMode=yes "$HOST" bash -s -- "$ROOT" "$JOBDIR" <<'EOF'
set -euo pipefail
ROOT=$1; JOBDIR=$2
[ -d "$ROOT/src" ] || { echo "susanoh から $ROOT が見えません" >&2; exit 1; }
[ ! -e "$JOBDIR" ] || { echo "$JOBDIR がすでにあります" >&2; exit 1; }
mkdir -p "$JOBDIR/code"
rsync -a "$ROOT/src" "$ROOT/configs" "$ROOT/scripts" "$ROOT/pyproject.toml" "$JOBDIR/code/"
EOF

# ジョブの設定（job.sh が読む）。値は printf %q で bash に安全に渡す
{
  printf 'JOBID=%q\n' "$JOBID"
  printf 'JOBDIR=%q\n' "$JOBDIR"
  printf 'NFS_ROOT=%q\n' "$ROOT"
  printf 'COMMIT=%q\n' "$COMMIT"
  printf 'CMD=%q\n' "$CMD"
  printf 'SUBMITTED=%q\n' "$(date -Is)"
} | ssh -o BatchMode=yes "$HOST" "cat > '$JOBDIR/job.env'"

# 3. tmux の中で実行
ssh -o BatchMode=yes "$HOST" "tmux new-session -d -s '$JOBID' 'bash $JOBDIR/code/scripts/remote/job.sh $JOBDIR'"

echo "投入しました: $JOBID"
echo "  コミット: $COMMIT"
echo "  susanoh の作業フォルダ: $JOBDIR"
echo "  進み具合: scripts/remote/status.sh $JOBID"
echo "  画面を見る: ssh -t ${HOST} tmux attach -t $JOBID   （抜けるときは Ctrl-b d）"
