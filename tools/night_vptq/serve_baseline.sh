#!/bin/bash
# 原始 0731 基线服务(官方原生 FP8/FP4 格式,非 vq2a8)。
# 2026-12-08 对齐 graph+32 全线(原 64/capture None;见 main.sh serve_up 注释);
# 不开 MTP(与量化侧同口径,避免投机解码干扰对比公平性)。
set -u
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_EXEC_TIMEOUT=3600
export ACL_DEVICE_SYNC_TIMEOUT=3600

MODEL=${MODEL:-/mnt/share/w00608002/weight/DeepSeek-V4-Flash-0731}
PORT=${PORT:-9000}

exec vllm serve "$MODEL" \
  --max-model-len 135000 \
  --safetensors-load-strategy 'prefetch' \
  --max-num-batched-tokens 4096 \
  --served-model-name dsv \
  --gpu-memory-utilization 0.85 \
  --enable-expert-parallel \
  --async-scheduling \
  --max-num-seqs 32 \
  --port "$PORT" \
  --block-size 128 \
  --no-enable-prefix-caching \
  --tokenizer-mode deepseek_v4 \
  --tool-call-parser deepseek_v4 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v4 \
  --trust-remote-code \
  --data-parallel-size 8 \
  --tensor-parallel-size 1 \
  --api-server-count 1 \
  --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 32], "max_cudagraph_capture_size": 32, "cudagraph_num_of_warmups": 1}' \
  --additional-config '{"enable_cpu_binding": "True"}'
