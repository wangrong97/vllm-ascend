#!/bin/bash
# 2026-12-09 凌晨 00:00 启动夜间链(S4 量化评测 → S5 基线 → S6 汇总;
# graph+32 全线,r1 口径)。到点环境自检(容器重置防御)→ 清停止标记 → 拉链。
set +e
TOOLS=/mnt/share/w00608002/work/VPTQ/vllm-ascend-vq2a8/tools/night_vptq
OUT=/mnt/share/w00608002/work/VPTQ/output/night_vptq
LOG=$OUT/night_launch.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

now=$(date +%s); t=$(date -d "00:00" +%s)
(( now >= t )) && t=$((t + 86400))
log "调度:等待 00:00(还有 $(( (t - now) / 60 )) 分钟)"

# 等待期间同时盯 NPU:被外部占用则顺延(每 10min 复查)
while [ $(date +%s) -lt $t ]; do
    sleep $(( t - $(date +%s) > 600 ? 600 : t - $(date +%s) ))
    if [ $(date +%s) -lt $t ]; then
        state=$(npu-smi info 2>/dev/null | python3 -c "
import sys, re
hbm = re.findall(r'(\d+)\s*/\s*98304', sys.stdin.read())
print('free' if len(hbm) == 8 and all(int(x) < 10000 for x in hbm) else 'busy')" 2>/dev/null)
        [ "$state" = busy ] && log "NPU 被外部占用,继续等(距 00:00 还有 $(( (t - $(date +%s)) / 60 )) 分钟)"
    fi
done

# ---- 环境自检(容器重置防御)----
if ! python3 -c "import vptq" >/dev/null 2>&1; then
    log "env: vptq 丢失,重注入 .pth"
    echo /mnt/share/w00608002/work/VPTQ/VPTQ > \
        /usr/local/python3.11.10/lib/python3.11/site-packages/vptq_dev.pth
fi
python3 -c "import vllm_ascend" >/dev/null 2>&1 \
    || log "env: ⚠️ vllm_ascend import 失败(若容器重置需人工恢复)"

rm -f $OUT/.night_halt $OUT/.repair_agent_stop
setsid nohup bash "${TOOLS}/night_vptq_supervisor.sh" > /dev/null 2>&1 &
setsid nohup bash "${TOOLS}/night_repair_agent.sh" > /dev/null 2>&1 &
log "supervisor + repair agent 已挂(00:00;graph+32 全线,S4→S5→S6,r1)"
