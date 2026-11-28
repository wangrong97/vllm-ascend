#!/usr/bin/env bash
# 双卡独立 W2A8 serve: DP2×EP2 + FULL_DECODE_ONLY decode 图 + chunked prefill
# 用途: 2 卡(默认 4,5)上做 off vs 混精EPLB A/B profiling(验证 Level-1/2 优化),
#       通常配合减层模型(convert/make_reduced_model.py 产物)使用。
# 与 run_pd_w2a8_eager_graph.sh 的 D 侧同形态, 但无 PD/mooncake/proxy — 单实例
# 直接对外服务, 混精 eplb driver 接线点(v2 model runner)与 D 侧完全一致。
#
# 用法: bash run_d2_w2a8_graph.sh
# 外部可配环境变量:
#   MODEL            模型目录(默认=减层 identity L12, 见 eval/run_d2_ab_profiling.sh)
#   DEVICES          ASCEND_RT_VISIBLE_DEVICES(默认 4,5)
#   PORT             服务端口(默认 9003)
#   EPLB_MODE=off|dynamic   混精 eplb 注入(默认 off)
#   EPLB_OPTIONS     MP_EPLB_OPTIONS_JSON 内容(swap-only 建议 R_vq2=0,R_mx4=0)
#   EPLB_MIGRATE=1   真实搬运(MP_EPLB_PLAN_ONLY=0); 须同设 EPLB_MIGRATE_UNSAFE=1
#   PROF_DIR         profiling 输出目录(设置即注入 --profiler-config, 暴露
#                    /start_profile /stop_profile; 不设=零开销)
#   KV_BYTES/MAX_LEN/MAX_SEQS/MEM_UTIL  资源旋钮(默认按减层模型收缩)
set -uo pipefail

REPO=/mnt/share/w00608002/work/eplb/vllm-ascend
MODEL=${MODEL:-/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103-L12}
BUILD="$REPO/build/vq2a8-gs32-runtime-ffn"
DEVICES=${DEVICES:-4,5}
PORT=${PORT:-9003}
EPLB_MODE=${EPLB_MODE:-off}
EPLB_OPTIONS=${EPLB_OPTIONS:-'{"K":8,"R_vq2":0,"R_mx4":0,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}'}

# ---- 量化方式: auto=按 MODEL config.json 识别(fp8|vq2a8) ----
QUANT=${QUANT:-auto}
if [[ "$QUANT" == "auto" ]]; then
  QUANT=$(python3 -c "import json;print(json.load(open('$MODEL/config.json')).get('quantization_config',{}).get('quant_method',''))")
  echo "[D2] QUANT 自动识别: $QUANT (来自 $MODEL/config.json)"
fi
[[ "$QUANT" =~ ^(fp8|vq2a8)$ ]] || { echo "无法识别的量化方式: '$QUANT'" >&2; exit 1; }

# ---- 资源旋钮(默认按减层模型收缩; gsm8k 短序列场景 MAX_LEN 8192 足够) ----
KV_BYTES=${KV_BYTES:-8589934592}
MAX_LEN=${MAX_LEN:-8192}
MAX_SEQS=${MAX_SEQS:-64}
MEM_UTIL=${MEM_UTIL:-0.9}

# ---- 前置检查: ABI v4 full_ffn 产物 ----
if [[ "$QUANT" == "vq2a8" ]]; then
  if [[ ! -f "$BUILD/libvq2a8_gs32_stage.so" || ! -f "$BUILD/mixed_w2w4_moe_ffn.o" ]]; then
    echo "缺 ABI v4 产物: $BUILD" >&2
    echo "构建命令(需已加载 CANN 环境):" >&2
    echo "  export BUILD=\"$BUILD\"; cd $REPO/csrc/mixed_w2w4_moe_ffn && bash run_mixed_w2w4_moe_ffn_esl.sh" >&2
    echo "  python3 $REPO/tools/build_vq2a8_gs32_stage.py --kernel-binary $REPO/csrc/mixed_w2w4_moe_ffn/mixed_w2w4_moe_ffn.o --cann \$ASCEND_TOOLKIT_HOME --build-dir $BUILD --jobs 4" >&2
    exit 1
  fi
fi
[[ -f "$MODEL/model.safetensors.index.json" ]] || { echo "缺权重: $MODEL"; exit 1; }

export OMP_PROC_BIND=false OMP_NUM_THREADS=10
export VLLM_CACHE_ROOT=/mnt/share/w00608002/.cache/vllm
export XDG_CACHE_HOME=/mnt/share/w00608002/.cache
export TRITON_CACHE_DIR=/mnt/share/w00608002/.cache/triton
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" 2>/dev/null || true
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-1800}
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_EXEC_TIMEOUT=3600 ACL_DEVICE_SYNC_TIMEOUT=3600
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# ---- eplb 环境注入(switch 源=MP_EPLB_*; 见 eplb_mp_driver.create_mp_eplb_driver) ----
EPLB_ENV=()
[[ "$EPLB_MODE" != "off" ]] && EPLB_ENV+=(MP_EPLB_MODE="$EPLB_MODE" MP_EPLB_OPTIONS_JSON="$EPLB_OPTIONS")
if [[ "${EPLB_MIGRATE:-0}" == "1" ]]; then
  EPLB_ENV+=("MP_EPLB_PLAN_ONLY=0")
  [[ -n "${EPLB_MIGRATE_UNSAFE:-}" ]] && EPLB_ENV+=("MP_EPLB_MIGRATE_UNSAFE=$EPLB_MIGRATE_UNSAFE")
fi

# ---- profiling 插槽 ----
PROF_WITH_STACK=${PROF_WITH_STACK:-false}
PC=(); [[ -n "${PROF_DIR:-}" ]] && PC=(--profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$PROF_DIR\", \"torch_profiler_with_stack\": $PROF_WITH_STACK}")
[[ -n "${PROF_DIR:-}" ]] && mkdir -p "$PROF_DIR" 2>/dev/null || true

COMMON=(
  --dtype bfloat16 --load-format safetensors
  --tensor-parallel-size 1 --data-parallel-size 2 --data-parallel-size-local 2 --data-parallel-backend mp
  --pipeline-parallel-size 1 --distributed-executor-backend mp
  --served-model-name dsv --gpu-memory-utilization "$MEM_UTIL" --block-size 32
  --max-model-len "$MAX_LEN" --max-num-batched-tokens 8192 --max-num-seqs "$MAX_SEQS"
  --kv-cache-memory-bytes "$KV_BYTES" --seed 0
  --no-async-scheduling --no-enable-prefix-caching --enable-chunked-prefill
  --api-server-count 1 --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4
  --enable-expert-parallel --expert-placement-strategy linear
  --all2all-backend flashinfer_all2allv
)
QUANT_ARGS=()
[[ "$QUANT" == "vq2a8" ]] && QUANT_ARGS=(--quantization vq2a8)

# 单实例同时承担 prefill(eager 分块)与 decode 图, 与 PD 的 D 侧同语义
D_COMPILATION='{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'

ASCEND_RT_VISIBLE_DEVICES="$DEVICES" HCCL_NPU_SOCKET_PORT_RANGE=25500-26500 \
  env "${EPLB_ENV[@]}" \
  python -u -m vllm.entrypoints.cli.main serve "$MODEL" "${COMMON[@]}" "${QUANT_ARGS[@]}" \
  --compilation-config "$D_COMPILATION" \
  --data-parallel-rpc-port 29553 --host 127.0.0.1 --port "$PORT" "${PC[@]}" \
  --additional-config '{"enable_flashcomm1": false, "mix_placement": false, "multistream_dsv4_dsa_overlap": false, "ascend_compilation_config": {"enable_npugraph_ex": false}}' &
V_PID=$!
echo "[D2] serve(graph·$QUANT·dp2ep2${EPLB_MODE:+ eplb=$EPLB_MODE}) pid=$V_PID devices=$DEVICES :$PORT"

trap 'echo "[D2] stopping"; kill $V_PID 2>/dev/null; sleep 10
  for p in $(ps -eo pid,cmd | awk "/vllm.entrypoints/ && !/awk/ {print \$1}"); do kill -9 "$p" 2>/dev/null; done' INT TERM EXIT

wait $V_PID
