#!/usr/bin/env bash
# run_d2_ab_profiling.sh — 双卡减层 profiling 编排(混精EPLB 开销测量)
#
# 背景: docs/eplb/EPLB_Profiling分析.md — TPOT 增量 92.7% 来自 129~172 个图内
# 插入点打断 NPU 流水线。层次1(ring 累计)+层次2(融合记账算子)已实现并成为
# 唯一实现(2026-11-28 起 MP_EPLB_FLUSH/MP_EPLB_FUSED_ACCOUNTING 开关删除,
# 旧 per_step 路径在 EP2 下确定性 wedge, 已连带移除)。
# 本编排在 2 张空闲卡(默认 4,5)上用减层模型对照:
#
#   off      EPLB 关闭(基线)
#   dyn_opt  优化后实现(ring 累计 + 融合算子), EPLB_MIGRATE=1 + UNSAFE=1,
#            swap-only R=0(与 eplb_pd8_eplb_1125 同口径)
#
# 判读: dyn_opt-off = 优化后 EPLB 完整开销(含真实搬运)。
#       (2026-11-28 实测 L12: +0.3ms/+2.1%; 旧路径对照 dyn_legacy 因 wedge
#        不可运行, 现场存 dyn_legacy_wedge_attempt1/)
# profiling trace 同时落盘, 可离线复算图内插入点数/各阶段算子耗时。
#
# 断点续跑: 组目录有 .done 跳过; .failed 重跑。
# 用法: bash run_d2_ab_profiling.sh [--groups "off dyn_opt"]
# 外部可配: OUT LAYERS(默认12) DEVICES(默认4,5) PORT(默认9003) MODEL_SRC NUM_PROMPTS
set -uo pipefail

REPO=/mnt/share/w00608002/work/eplb/vllm-ascend
OUT=${OUT:-/mnt/share/w00608002/work/eplb/output/d2_ab_levels_1128}
LAYERS=${LAYERS:-12}
DEVICES=${DEVICES:-4,5}
PORT=${PORT:-9003}
NUM_PROMPTS=${NUM_PROMPTS:-64}
MODEL_SRC=${MODEL_SRC:-/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103}
REDUCED=${REDUCED:-${MODEL_SRC}-L${LAYERS}}
AB_GROUPS="off dyn_opt"
[[ "${1:-}" == "--groups" ]] && AB_GROUPS=$2
mkdir -p "$OUT"
log() { echo "[ab][$(date '+%F %T')] $*" | tee -a "$OUT/orchestrator.log"; }

hbm_all() {  # HBM 列右对齐(4位数双空格), 容忍多空格; 偶发截断重试
  local out n i
  for i in 1 2 3 4 5; do
    out=$(npu-smi info 2>/dev/null | grep -oE "[0-9]+ +/ 98304" | awk '{print $1}')
    n=$(grep -c . <<< "$out")
    (( n >= 8 )) && { echo "$out"; return; }
    sleep 2
  done
  echo "$out"
}
hbm_of() { hbm_all | awk -v i=$(($1 + 1)) 'NR==i{print $1; exit}'; }

# ---- 预检: 目标卡空闲(HBM 低 + 本命名空间无 davinci 进程) ----
mapfile -t DEVS <<< "$(tr ',' '\n' <<< "$DEVICES" | tr -d ' ')"
log "预检: cards=[${DEVS[*]}] port=$PORT layers=$LAYERS out=$OUT"
for d in "${DEVS[@]}"; do
  H=$(hbm_of "$d")
  if [[ -z "$H" || "$H" -gt 8000 ]]; then
    log "卡 $d HBM=${H:-?}MB 未空闲(>8000MB 或查询失败) — 其他容器占用不可清, 换卡或等释放"
    exit 1
  fi
  log "  card $d HBM=${H}MB ok"
done
HOLDERS=0
for p in $(ls /proc | grep -E '^[0-9]+$'); do
  ls -l "/proc/$p/fd" 2>/dev/null | grep -q davinci && { echo "holder: $p"; HOLDERS=$((HOLDERS+1)); }
done
(( HOLDERS > 0 )) && { log "本命名空间有 $HOLDERS 个 NPU 进程, 先清理"; exit 1; }
ss -tlnp 2>/dev/null | grep -q ":$PORT " && { log "端口 $PORT 被占"; exit 1; }

# ---- 减层模型(缺则建, 软链零拷贝) ----
if [[ ! -f "$REDUCED/model.safetensors.index.json" ]]; then
  log "构建减层模型: $LAYERS 层 -> $REDUCED"
  python3 "$REPO/tools/eplb/convert/make_reduced_model.py" \
    --src "$MODEL_SRC" --dst "$REDUCED" --layers "$LAYERS" || exit 1
else
  log "减层模型已存在: $REDUCED (config num_hidden_layers=$(python3 -c "import json;print(json.load(open('$REDUCED/config.json'))['num_hidden_layers'])"))"
fi

# ---- 三组串行 ----
for g in $AB_GROUPS; do
  [[ -f "$OUT/$g/.done" ]] && { log "跳过已完成组: $g"; continue; }
  rm -f "$OUT/$g/.failed"
  case "$g" in
    off)      GARGS=(off) ;;
    dyn_opt)  GARGS=(dynamic) ;;
    *) log "未知组: $g"; exit 1 ;;
  esac
  log "==== 组 $g 开始 (mode=${GARGS[0]}) ===="
  if OUT="$OUT" MODEL="$REDUCED" DEVICES="$DEVICES" PORT="$PORT" NUM_PROMPTS="$NUM_PROMPTS" \
       bash "$REPO/tools/eplb/eval/d2_ab_group.sh" "$g" "${GARGS[@]}" >> "$OUT/$g.group_stdout.log" 2>&1; then
    log "==== 组 $g 完成 ===="
  else
    log "==== 组 $g 失败(见 $OUT/$g/) ===="
  fi
done

# ---- 汇总 ----
SUMMARY="$OUT/SUMMARY.md"
{
  echo "# 双卡减层 A/B — 层次1/2 优化验证"
  echo ""
  echo "- 日期: $(date '+%F %T')  卡: [${DEVS[*]}]  模型: $(basename "$REDUCED") (L$LAYERS, DP2×EP2)"
  echo "- 负载: gsm8k_gen_0_shot_cot_str_perf × $NUM_PROMPTS 条; 各组同码同参, 仅 EPLB 开关不同"
  echo ""
  echo "| 组 | TPOT avg | TPOT p99 | ITL avg | ITL p90 | ITL p99 | 输出吞吐 | traces | eplb日志行 |"
  echo "|---|---|---|---|---|---|---|---|---|"
  for g in $AB_GROUPS; do
    M="$OUT/$g/metrics.txt"
    [[ -f "$M" ]] || continue
    v() { sed -n "s/^$1=//p" "$M" | head -1; }
    ST=$([[ -f "$OUT/$g/.done" ]] && echo "" || echo " (未完成)")
    echo "| $g$ST | $(v TPOT_avg) | $(v TPOT_p99) | $(v ITL_avg) | $(v ITL_p90) | $(v ITL_p99) | $(v OutputTokThru) | $(v traces) | $(v mp_eplb_lines) |"
  done
  echo ""
  echo "判读: dyn_opt−off = 优化后 EPLB 完整开销(含真实搬运; 2026-11-28 L12 实测 +2.1%)。"
  echo "trace 位于各组 profiling/, 可用 torch_npu profiler analyse 离线复算插入点数与各阶段耗时。"
} | tee "$SUMMARY"
log "SUMMARY -> $SUMMARY"
