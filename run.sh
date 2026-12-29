#!/usr/bin/env bash
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
# export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15
# 注: 本机 (CANN 9.1.0 + torch_npu 2.10.0.post4) 上 ASCEND_RT_VISIBLE_DEVICES 重映射
# 会导致 HCCL 追加通信域初始化失败 (ra init failed, error 19),
# 改用 --device-ids 让 worker 直接绑定物理卡号 (直通模式), 不要再设 ASCEND_RT_VISIBLE_DEVICES。

LOG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/log"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/vllm_$(date +%Y%m%d_%H%M%S).log"
echo "日志输出到: $LOG_FILE"

vllm serve /home/weight/DeepSeek-V4-Flash-0731-w8a8 \
    --device-ids 8,9,10,11,12,13,14,15 \
    --max-model-len 133120 \
    --max-num-batched-tokens 4096 \
    --served-model-name dsv4 \
    --gpu-memory-utilization 0.94 \
    --max-num-seqs 16 \
    --tensor-parallel-size 1 \
    --data-parallel-size 8 \
    --enable-expert-parallel \
    --tokenizer-mode deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --no-enable-prefix-caching \
    --model-loader-extra-config='{"enable_multithread_load": true, "num_threads": 128}' \
    --quantization ascend \
    --port 9000 \
    --block-size 128 \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
    --additional-config '
    {"enable_cpu_binding": true,
    "multistream_overlap_shared_expert": true}' \
    "$@" \
    >> "$LOG_FILE" 2>&1
