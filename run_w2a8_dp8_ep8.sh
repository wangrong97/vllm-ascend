#!/usr/bin/env bash
# =============================================================================
# DeepSeek-V4-Flash W2A8 服务 —— PD 混部 · DP8 · EP8(feat/test_vq2a8_v0.3_op2)
#
# 整理自 eplb 线已跑通的 run_w2a8_graph{,_b4}.sh / run_w2a8_eager_s4.sh,
# 适配本分支(_OP2_)的硬约束:
#   - gs32 内核已随 vllm_ascend_C 打包(注册算子 mixed_w2_w4_..._down_weight_nz),
#     additional-config 的 vq2a8 块必须为空(非空直接 ValueError,见
#     vq2a8_gs32_contract.validate_gs32_options);执行模式只由
#     enforce_eager / compilation_config 选择;
#   - EP 尺寸支持 (1,2,4,8),DP8+EP8 合法。
# PD 混部 = 单实例同引擎做 prefill+decode(全 8 卡),非 PD 分离。
#
# 用法:
#   bash run_w2a8_dp8_ep8.sh               # 默认:prefill=eager + decode=graph B1
#   MODE=eager     bash run_w2a8_dp8_ep8.sh  # 全 eager + MAX_SEQS 大并发(评测提速用)
#   PORT=9001 MODEL=<dir> bash run_w2a8_dp8_ep8.sh
#
# 说明:
#  * cudagraph_mode=FULL_DECODE_ONLY = 「只在 decode 捕图重放,prefill 恒 eager」;
#  * 本分支(OP2)整图路由行容量硬编码 8(vq2a8_gs32.DEFAULT_GRAPH_ROW_CAPACITY,
#    单请求 × topk≤8)——整图只能按 B1 捕(capture [1] 锁死,max-num-seqs 可大于 1:
#    decode batch=1 重放整图,batch>1 的步自动落 eager 路径,混合执行)。
#    eplb 线的 B4(routed_rows=192)是旧运行时配置,本分支捕图即越界报错,
#    故不提供 graph_b4;纯大并发用 MODE=eager;
#  * prefill 吞吐由 MAX_TOKENS 控制;eval 提速 = MODE=eager MAX_SEQS=32 +
#    评测端 WORKERS 同步开大。
# =============================================================================
set -u

# /dev/shm 守门(eplb 线同款)
shm_size_guard() {
    local avail
    avail=$(df -m /dev/shm 2>/dev/null | awk 'NR==2{print $4}')
    if [[ -n "$avail" && "$avail" -lt 1024 ]]; then
        mount -o remount,size=16G /dev/shm 2>/dev/null \
            || echo "[shm-guard] remount /dev/shm 失败(权限?),继续" >&2
    fi
}
shm_size_guard

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_EXEC_TIMEOUT=3600
export ACL_DEVICE_SYNC_TIMEOUT=3600
# MRV2 是 GS32 DP 执行的硬要求(缺省会报 "GS32 DP execution requires MRV2")
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn

MODEL=${MODEL:-/mnt/share/w00608002/weights/DeepSeek-V4-Flash-0731-vptq-final-block32-vq2a8}
PORT=${PORT:-9000}
MODE=${MODE:-graph}   # graph=prefill eager + decode 图B1/大并发自动落 eager;eager=全 eager
MAX_TOKENS=${MAX_TOKENS:-4096}   # prefill 分块(eager 段的吞吐旋钮)
# 并发序列数(每 DP rank),参照 BF16 线官方配置取 64:
#  * eager 模式:serial 内核形状动态,64 直接生效;
#  * graph 模式:decode batch=1 时重放 B1 整图,batch>1 的步自动走 eager
#    路径(捕图集合只锁 [1],超出不捕)—— 低并发享图延迟、高并发拿 eager 吞吐。
#  * 不开 dspark 投机(W2A8 若要用需 method=dspark + 5 token + 官方 0731 草稿,
#    见 vq2a8_gs32_dspark.py 校验,默认关闭)。
MAX_SEQS=${MAX_SEQS:-64}
ASYNC=${ASYNC:-0}     # ASYNC=1 试异步调度(BF16 线默认;W2A8 历史为同步,默认同步)
PROF=${PROF:-0}       # PROF=1 开 torch profiler
PROF_DIR=${PROF_DIR:-/home/w00608002/vllm_profiling}

COMMON=(
  --max-model-len 135000
  --safetensors-load-strategy 'prefetch'
  --max-num-batched-tokens "$MAX_TOKENS"
  --served-model-name dsv
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.85}"   # graph 捕图 warmup 需余量(0.9 实测 OOM;12-08)
  --enable-expert-parallel
  $([ "$ASYNC" = 1 ] && echo --async-scheduling || echo --no-async-scheduling)
  --port "$PORT"
  --block-size 32
  --no-enable-prefix-caching
  --tokenizer-mode deepseek_v4
  --tool-call-parser deepseek_v4
  --enable-auto-tool-choice
  --reasoning-parser deepseek_v4
  --trust-remote-code
  --data-parallel-size 8
  --tensor-parallel-size 1
  --api-server-count 1
)
[ "$PROF" = 1 ] && COMMON+=(
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "'$PROF_DIR'", "torch_profiler_with_stack": false}'
)

case "$MODE" in
  graph)          # ⚠️ 当前不可用(2026-12-07 实测 64/32/8 三档全失败):
                  # GS32 fresh-prefill warmup(worker.py profile_prefill_latency)
                  # 的 4096-token 假 batch 产生 2048 长 DSA metadata,超出
                  # dsa_v1.py DSA_METADATA_BUFFER_SIZE=1024 硬编码 → RuntimeError,
                  # 与 max_num_seqs/capture 大小无关。修 DSA buffer 动态化后方可启用。
                  # (GS32 校验本身允许 max_num_seqs≤64,此档位配置无误。)
    gseqs=$MAX_SEQS
    [ "$gseqs" -gt 64 ] && gseqs=64
    COMMON+=(--max-num-seqs "$gseqs"
      --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, '$gseqs'], "max_cudagraph_capture_size": '$gseqs', "cudagraph_num_of_warmups": 1}')
    ;;
  eager)          # 全 eager:内核走 serial 路径(enforce_eager + 图模式 NONE)
    COMMON+=(--max-num-seqs "$MAX_SEQS" --enforce-eager)
    ;;
  *) echo "MODE 取值:graph | eager(当前:$MODE)"; exit 1 ;;
esac

# 注意:vq2a8 键必须不带任何选项(OP2 分支约束),只保留平台级键
exec vllm serve "$MODEL" "${COMMON[@]}" \
  --additional-config '{"enable_cpu_binding": "True", "ascend_compilation_config": {"enable_npugraph_ex": false}, "multistream_dsv4_dsa_overlap": false}'
