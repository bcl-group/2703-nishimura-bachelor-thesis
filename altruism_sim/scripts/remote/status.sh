#!/usr/bin/env bash
# europa から susanoh の計算の進み具合を見る。
#
#   scripts/remote/status.sh            実行中・ローカルに残っているジョブの一覧と、最近終わったジョブ
#   scripts/remote/status.sh <ジョブ ID>  そのジョブの状態とログの最後の 20 行
set -euo pipefail

HOST=${ALTSIM_REMOTE_HOST:-nishimura@susanoh}
SCRATCH=${ALTSIM_REMOTE_SCRATCH:-/var/tmp/nishimura}
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
LOGS="$ROOT/results/logs"

clean() { tr '\r' '\n' | grep -v '^$'; }    # 進捗表示（\r で上書き）を行に分ける

if [ $# -eq 0 ]; then
  echo "== susanoh: $(ssh -o BatchMode=yes "$HOST" uptime)"
  echo "== susanoh 上のジョブ（$SCRATCH）"
  ssh -o BatchMode=yes "$HOST" bash -s -- "$SCRATCH" <<'EOF'
SCRATCH=$1
found=0
for d in "$SCRATCH"/*/; do
  [ -f "$d/status" ] || continue
  found=1
  id=$(basename "$d")
  tmux has-session -t "$id" 2>/dev/null && tm="tmux あり" || tm="tmux なし"
  prog=$(tail -c 2000 "$d/job.log" 2>/dev/null | tr '\r' '\n' | grep '^\[' | tail -1)
  echo "$id  [$(cat "$d/status")]  ($tm)  ${prog}"
done
[ $found = 1 ] || echo "（なし）"
EOF
  echo "== 最近 NFS に保存されたジョブのログ（$LOGS）"
  ls -t "$LOGS"/[0-9]*_*.log 2>/dev/null | head -5 | while read -r f; do
    echo "$(basename "$f" .log)  $(grep 'status:' "$f" | tail -1 | sed 's/.*status: //')"
  done
  exit 0
fi

ID=$1
LOCAL=$(ssh -o BatchMode=yes "$HOST" "cat '$SCRATCH/$ID/status' 2>/dev/null && echo ---- && tail -c 20000 '$SCRATCH/$ID/job.log'" || true)
if [ -n "$LOCAL" ]; then
  echo "== susanoh 上: $SCRATCH/$ID"
  echo "$LOCAL" | clean | tail -20
elif [ -f "$LOGS/$ID.log" ]; then
  echo "== 終了済み（susanoh のローカルは削除済み）。ログ: $LOGS/$ID.log"
  clean < "$LOGS/$ID.log" | tail -20
else
  echo "ジョブ $ID が見つかりません" >&2
  exit 1
fi
