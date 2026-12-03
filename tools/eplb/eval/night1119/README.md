# night1119 夜间编排（evalscope 精度三组重跑）

- 评测方式：`run_evalscope_accuracy.py`（gpqa + aime25，repeats=5，concurrency=256，
  thinking high，t=1.0/top-p 1/seed 0，max-tokens 131072）
- 机制继承 night1118：00:00+8卡 gate / 组级断点 / 90min watchdog / 停服 60s HCCL
  缓冲 / E1 OOM 降档一次 / E4 乱码熔断留样 / supervisor 60s 重拉+30min 3 次熔断

## 链（全部重跑，不复用旧成绩）

| 组 | P | D | target | 门禁 |
|---|---|---|---|---|
| E1_fp8 | FP8 原始 | FP8 原始 | baseline | smoke 宽松 |
| E2_w2a8 | noperm-export | noperm-export | vq2a8 | smoke 宽松 |
| E4_mixed | attnD(E3 产物) | repack | vq2a8 | **smoke 严格(1081+长度)，不过即 .halt 留样** |

## 日志与标记

- 输出：`eplb/output/night_exp_20261119/`（main.log / supervisor.log / serve_E*.log /
  evalscope/E*_*/ 官方 report+predictions）
- 标记：`.e1_done/.e2_done/.e4_done`（组完成）`.finished`（全链）`.halt`（熔断，
  排障后 rm 再启 supervisor 续跑未完成组）

## 用法

```bash
setsid nohup bash /mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/eval/night1119/night_exp_supervisor.sh > /dev/null 2>&1 &
```

主脚本内置 `00:00 (2026-11-20) gate` + 8 卡空闲 gate（<10G×8 稳定 60s，deadline 2h）。

## 新分支（op2 同步后）风险注记

- E2/E4 走 op2 grouped-FFN kernel（6a6bba0e3 同步上游），E4 的 D=repack 在新 kernel
  下首次验证——smoke 严格门禁兜底，失败熔断留样不空烧。
- evalscope 无 dataset 级断点：组失败整组重跑（supervisor 拉起）。
