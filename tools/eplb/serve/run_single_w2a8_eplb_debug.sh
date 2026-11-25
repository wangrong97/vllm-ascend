#!/usr/bin/env bash
# 单实例混精 EPLB 调试形态: 仅后四卡(4-7), DP4×EP4, 无 PD/无 kv-transfer/无 profiling。
# 用途: EPLB_MIGRATE bring-up 流程调试(真实搬运, swap-only 建议), 快速起停迭代。
# 用法: bash run_single_w2a8_eplb_debug.sh [port]
#   EPLB_MODE/EPLB_OPTIONS/EPLB_MIGRATE/EPLB_MIGRATE_UNSAFE 同 PD 脚本语义
#   (EPLB_MIGRATE=1 时默认 swap-only options 见下方默认值)
set -uo pipefail

REPO=/mnt/share/w00608002/work/eplb/vllm-ascend
MODEL=${MODEL:-/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-export-20261103}
BUILD="$REPO/build/vq2a8-gs32-runtime-ffn"
PORT=${1:-9002}
EPLB_MODE=${EPLB_MODE:-dynamic}
# bring-up 默认 swap-only: op2 bank 无 spare 尾槽(§11 #3), R=0 避免 FILL 越界
EPLB_OPTIONS=${EPLB_OPTIONS:-'{"K":8,"R_vq2":0,"R_mx4":0,"n_stage":2,"w_lo":0.2,"w_hi":5.0,"ewma_lambda":0.05}'}
EPLB_MIGRATE=${EPLB_MIGRATE:-1}

[[ -f "$BUILD/libvq2a8_gs32_stage.so" && -f "$BUILD/mixed_w2w4_moe_ffn.o" ]] || { echo "缺 ABI v4 产物: $BUILD" >&2; exit 1; }
[[ -f "$MODEL/model.safetensors.index.json" ]] || { echo "缺权重: $MODEL" >&2; exit 1; }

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

EPLB_ENV=()
if [[ "$EPLB_MODE" != "off" ]]; then
  EPLB_ENV+=(MP_EPLB_MODE="$EPLB_MODE" MP_EPLB_OPTIONS_JSON="$EPLB_OPTIONS")
fi
if [[ "$EPLB_MIGRATE" == "1" ]]; then
  EPLB_ENV+=("MP_EPLB_PLAN_ONLY=0")
  [[ -n "${EPLB_MIGRATE_UNSAFE:-}" ]] && EPLB_ENV+=("MP_EPLB_MIGRATE_UNSAFE=$EPLB_MIGRATE_UNSAFE")
  [[ -n "${MP_EPLB_P2_SYNC:-}" ]] && EPLB_ENV+=("MP_EPLB_P2_SYNC=$MP_EPLB_P2_SYNC")
fi

echo "[single-eplb] devices=4-7 :$PORT eplb=$EPLB_MODE migrate=$EPLB_MIGRATE opts=$EPLB_OPTIONS"
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 HCCL_NPU_SOCKET_PORT_RANGE=22500-25000 \
  env "${EPLB_ENV[@]}" \
  python -u -m vllm.entrypoints.cli.main serve "$MODEL" \
  --dtype bfloat16 --load-format safetensors \
  --tensor-parallel-size 1 --data-parallel-size 4 --data-parallel-size-local 4 --data-parallel-backend mp \
  --pipeline-parallel-size 1 --distributed-executor-backend mp \
  --served-model-name dsv --gpu-memory-utilization 0.9 --block-size 32 \
  --max-model-len 135000 --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --kv-cache-memory-bytes 17179869184 --seed 0 \
  --no-async-scheduling --no-enable-prefix-caching --enable-chunked-prefill \
  --api-server-count 1 --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --enable-expert-parallel --expert-placement-strategy linear \
  --all2all-backend flashinfer_all2allv \
  --quantization vq2a8 \
  --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_flashcomm1": false, "mix_placement": false, "multistream_dsv4_dsa_overlap": false, "ascend_compilation_config": {"enable_npugraph_ex": false}}' \
  --host 127.0.0.1 --port "$PORT"
