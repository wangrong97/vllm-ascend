# 夜间任务:VPTQ 量化 → 服务验证 → 评测对比 → OverThinking 挂载

编排结构参考 `work/vllm-ascend/tools/glm53flash/night3`(launch→supervisor→main 三层)。
**评测使用仓库自带 evalscope 套件**(`tools/tests/run_vq2a8_evalscope_accuracy.sh`,
数据 gpqa(198)+ aime25(30),离线包 `/mnt/share/g00872988/vq2a8-eval-data`),
每题 `--repeats 5`、thinking、t=1/top_p=1/seed=0、输出预算 131072 —— 不自构造数据集。

## 链路

```
01:00 起
S0  evalscope 就绪检查(缺失则按仓库文档安装:wheelhouse pyarrow + requirements;
    失败 → halt 并提示按 docs/vq2a8/vq2a8_accuracy.md 补 wheel)
S1  VPTQ 真实量化(final.sh all:0731 重生成 BF16 → 旋转 Hessian → 32×32 量化 → v3 导出)
S2  量化权重起 vllm 服务 + 对话验证(失败**无限修复重试直到成功**——不回退、不熔断;
    每轮清残进程重启服务,10 轮未过进入 30min 冷却后继续)
S3  构造探针(离线包 aime25 题 prefix + 量化服务采样配对——p50c 算法固有输入,非评测数据集)
S4  量化评测:gpqa + aime25,各 5 次(run_vq2a8_evalscope_accuracy,target=vq2a8)
S5  原始 0731 基线服务 + 同口径评测(target=baseline)
S6  对比归档(REPORT.md:报告位置 + export_failed 标注)
S7  p50c overthinking 挂载(measure 稠密源 + edit 写 MXFP4 回退字段 → 新 v3)
S8  编辑后权重评测(同口径)→ REPORT 追加前后对比
```

## 文件

| 脚本 | 作用 |
|---|---|
| `launch_night_vptq.sh` | 等待 01:00 挂 supervisor(`NOW=1` 立即) |
| `night_vptq_supervisor.sh` | 60s 重拉 + 30min≥3 次空转熔断 → autofix(vllm 残进程/third_party 空壳/.pth 丢失)→ `.night_halt` |
| `night_vptq_main.sh` | 主链:阶段 `.done` 断点续跑;**20min 卡死守护**(日志无推进杀重试,3 次熔断);8 卡 gate;停服 60s HCCL 缓冲 |
| `build_probes_aime.py` | aime 题 → 服务采样 → 自动配对探针 |
| `serve_baseline.sh` | 原始 0731 基线服务(官方原生格式,异步+block128+seqs64,不开 MTP 保口径公平) |

## 用法

```bash
setsid nohup bash tools/night_vptq/launch_night_vptq.sh > /dev/null 2>&1 &
# 断点续跑:直接再挂(main 秒过 done 阶段)
# 熔断恢复:排障后 rm /mnt/share/w00608002/work/VPTQ/output/night_vptq/.night_halt 再挂
# 立即模式(调试):NOW=1 bash launch_night_vptq.sh
```

## 产物

- 评测与报告:`/mnt/share/w00608002/work/VPTQ/output/night_vptq/<日期>/`
  (`REPORT.md` + `eval_{quant,base,edited}/` + `probes_archive.json` + `ot_work/`)
- 权重:`/mnt/share/w00608002/weights/`(量化 v3、编辑后 `dsv4-ot-edited-v3`)

## 守护与恢复语义

- **killer**(10-25min 杀进程):S1 内部自带幂等;其余阶段由 supervisor 60s 重拉 + 阶段断点覆盖;
- **20min 卡死**:每阶段经 `guard_run`(日志 mtime 20min 无更新 → 杀进程组重来;3 次 → halt);
- **确定性失败**:自产 v3 若对话验证失败(导出布局风险)自动回退 1103 真实导出完成全链,并在 REPORT 标注;
- **断点**:重跑 main 秒过已完成阶段(`.state/sX.done`)。

## 已知风险(晨起先看)

1. **evalscope 未装**且本机外网不稳 —— S0 会尝试安装,失败即 halt(按文档补
   litellm 等 wheel 后重跑,evalscope 1.12.0 / numpy 1.26.4 / pyarrow 25.0.1);
2. `export_vq2a8` 的 intra-tile 布局未与运行时内核终验 —— S2 对话验证是拦网;
   若为确定性布局错误,S2 会按用户指示**无限重试不放弃**(链会停在 S2,晨起看日志);
3. repeats=5 + 131072 输出预算 + thinking 下,单侧评测可能耗时很长(gpqa 990 条 +
   aime25 150 条)—— 若超夜,可 `REPEATS=3` 重挂或分晚跑;
4. S5 基线用异步+block128(官方口径)与量化侧(eager+block32)吞吐不同,精度口径一致
   (同 t=1/seed/预算),不影响对比;
5. 探针"repeat"由长度+循环签名自动挑选,循环签名缺失时退化为长度对比(脚本会标注)。
