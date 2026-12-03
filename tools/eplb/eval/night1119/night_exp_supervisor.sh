#!/usr/bin/env bash
# supervisor(继承 night1118): 60s 检测编排不在 → 拉起; 30min 内 ≥3 次拉起 → 确定性失败熔断
set -uo pipefail
DIR=$(cd "$(dirname "$0")" && pwd)
OUT=/mnt/share/w00608002/work/eplb/output/night_exp_20261119
LOG=$OUT/supervisor.log
mkdir -p "$OUT"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
PULLS=0 WINDOW_START=$(date +%s)
while :; do
    [[ -f "$OUT/.finished" ]] && { log "全部完成, 退出"; exit 0; }
    [[ -f "$OUT/.halt" ]] && { log "熔断态(.halt), 退出(排障后 rm .halt 再启)"; exit 0; }
    if ! pgrep -f "night_exp_1119[.]sh" >/dev/null; then
        now=$(date +%s)
        (( now - WINDOW_START > 1800 )) && { PULLS=0; WINDOW_START=$now; }
        PULLS=$((PULLS + 1))
        log "编排不在, 拉起(30min 内第 $PULLS 次)"
        setsid nohup bash "$DIR/night_exp_1119.sh" >> "$LOG" 2>&1 &
        if (( PULLS >= 3 )); then
            log "空转检测: 30min 内已拉起 $PULLS 次 → 确定性失败, 熔断"
            touch "$OUT/.halt"
            exit 1
        fi
    fi
    sleep 60
done
