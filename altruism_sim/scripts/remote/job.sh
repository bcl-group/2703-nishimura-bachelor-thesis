#!/usr/bin/env bash
# susanoh の tmux の中で動く（scripts/remote/submit.sh が起動する。直接は使わない）。
#
#   bash job.sh <作業フォルダ>     例: /var/tmp/nishimura/20261218-230000_test
#
# ② ローカルのコピーで、計算を nice -n 19 で実行する（結果はローカルの code/results/ に書く）
# ③ 作られた results/<実験名>/<日時>/ を NFS の results/ に保存する。NFS に同じフォルダがあれば保存しない（上書きしない）
#    ジョブのログは NFS の results/logs/<ジョブ ID>.log に保存する
# ④ 保存したファイルをチェックサムで比べて全部一致したら、ローカルの作業フォルダだけを消す（NFS は消さない）
#    計算が失敗したとき・保存や確認に失敗したときは、ローカルを残す
#
# 状態は <作業フォルダ>/status に書く: RUNNING / SAVING / DONE / FAILED: <理由>
set -uo pipefail

JOBDIR=$1
# shellcheck disable=SC1091
source "$JOBDIR/job.env"
LOG="$JOBDIR/job.log"
STATUS="$JOBDIR/status"
PY="$NFS_ROOT/.venv/bin/python"
NFS_RESULTS="$NFS_ROOT/results"
SCRATCH_PREFIX=/var/tmp/nishimura/

say() { echo "[job $(date -Is)] $*" | tee -a "$LOG"; }
set_status() { echo "$*" > "$STATUS"; say "status: $*"; }

save_log_to_nfs() {
  # ログは追記していくので、最後に毎回コピーし直す（ジョブ ID ごとのファイルなので他の結果は上書きしない）
  mkdir -p "$NFS_RESULTS/logs" && cp "$LOG" "$NFS_RESULTS/logs/$JOBID.log"
}

set_status RUNNING
say "job $JOBID  commit $COMMIT  host $(hostname)  submitted $SUBMITTED"
say "command: $CMD"

# ② 計算
cd "$JOBDIR/code"
export PYTHONPATH="$JOBDIR/code/src"          # NFS の .venv に入っている altsim より、ローカルのコピーを先に使う
export ALTSIM_GIT_COMMIT="$COMMIT" ALTSIM_GIT_DIRTY=false PY
"$PY" -c "import altsim, sys; assert altsim.__file__.startswith('$JOBDIR/code/src'), altsim.__file__" \
  || { set_status "FAILED: altsim がローカルのコピーから読まれていません"; save_log_to_nfs; exit 1; }
say "niceness of the command: $(nice -n 19 nice)"
nice -n 19 bash -c "$CMD" 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
say "command finished with exit code $RC"

# ③ NFS へ保存
set_status SAVING
OK=1
SAVED=()
shopt -s nullglob
for d in results/*/*/; do
  d=${d%/}
  rel=${d#results/}                            # <実験名>/<日時>
  [ "${rel%%/*}" = logs ] && continue
  dest="$NFS_RESULTS/$rel"
  if [ -e "$dest" ]; then
    say "ERROR: $dest がすでにあるので保存しません（上書きしない）"
    OK=0; continue
  fi
  mkdir -p "$(dirname "$dest")"
  if ! rsync -a "$d/" "$dest/"; then
    say "ERROR: $rel の保存に失敗"; OK=0; continue
  fi
  # 確認: チェックサムで比べて、違うファイルが 1 つも無いこと
  diff=$(rsync -anc --itemize-changes "$d/" "$dest/")
  n_local=$(find "$d" -type f | wc -l)
  n_nfs=$(find "$dest" -type f | wc -l)
  if [ -n "$diff" ] || [ "$n_local" != "$n_nfs" ]; then
    say "ERROR: $rel の確認に失敗（ファイル数 $n_local / $n_nfs）: $diff"; OK=0; continue
  fi
  say "saved and verified: $dest ($n_nfs files)"
  SAVED+=("$rel")
done
[ ${#SAVED[@]} -gt 0 ] || say "WARNING: 保存する結果がありませんでした"

# ④ ローカルの削除
if [ "$RC" -ne 0 ]; then
  set_status "FAILED: 計算が終了コード $RC で終わりました（ローカルを残します: $JOBDIR）"
elif [ "$OK" -ne 1 ]; then
  set_status "FAILED: NFS への保存か確認に失敗しました（ローカルを残します: $JOBDIR）"
else
  set_status "DONE: 保存 ${#SAVED[@]} 件（${SAVED[*]:-なし}）。ローカルの作業フォルダを削除します"
  save_log_to_nfs || { set_status "FAILED: ログを NFS に保存できませんでした（ローカルを残します）"; exit 1; }
  cmp -s "$LOG" "$NFS_RESULTS/logs/$JOBID.log" || { set_status "FAILED: ログの確認に失敗（ローカルを残します）"; exit 1; }
  case "$JOBDIR" in
    "$SCRATCH_PREFIX"?*) cd / && rm -rf -- "$JOBDIR" ;;
    *) echo "作業フォルダが $SCRATCH_PREFIX の下ではないので消しません: $JOBDIR" ;;
  esac
  exit 0
fi
save_log_to_nfs
exit 1
