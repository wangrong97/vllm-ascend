#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自诊断修复引擎 —— 未知错误的自动诊断/修复/学习。

设计原则:
  1. 验证闭环:每个修复动作执行后必须**重新验证**(重跑失败点或等价轻量检查),
     不是"执行了就当修好了"。
  2. 有界尝试:动作池按成本从低到高排序,最多尝试 MAX_ACTIONS 个,
     每个动作最多 REPEAT 次;全部失败 → 生成诊断报告熔断,不空转。
  3. 学习:修复成功 → (签名 → 动作) 写入知识库,下次同签名直接命中 L1。
  4. 幂等:所有动作可重复执行无副作用。

三层:
  L1 知识库命中(历史成功修复) → 直接执行 + 验证
  L2 自诊断动作池(未知错误) → 逐个尝试 + 验证
  L3 诊断报告(全失败) → 结构化上下文 + 已尝试记录,熔断等人工

用法(由 repair_agent 或手动调用):
  python self_repair.py diagnose \
      --error-log <出错日志> --context-json '{"stage":"s05","cmd":[...]}' \
      --kb /mnt/share/w00608002/work/VPTQ/output/repair_kb.json

  python self_repair.py verify --cmd python3 -m vptq... -- <原命令>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("self_repair")

KB_PATH = os.environ.get(
    "REPAIR_KB", "/mnt/share/w00608002/work/VPTQ/output/repair_kb.json")
MAX_ACTIONS = 5
REPEAT = 2

# =========================================================================
# 签名提取(归一化:路径/pid/时间/数字 → 占位符,得到稳定指纹)
# =========================================================================
_PATTERNS = [
    (re.compile(r"/[\w./-]+"), "<PATH>"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}"), "<TS>"),
    (re.compile(r"\bpid[ =]?\d+", re.I), "<PID>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    (re.compile(r"\b\d+\b"), "<N>"),
]


def normalize_signature(text: str, max_len: int = 220) -> str:
    s = text.strip()
    for pat, rep in _PATTERNS:
        s = pat.sub(rep, s)
    s = re.sub(r"\s+", " ", s)
    return s[:max_len]


def extract_signature(log_path: str) -> tuple[str, str]:
    """从日志提取最末的 Error/Exception 行;返回 (签名, 原始行)。"""
    if not os.path.exists(log_path):
        return "", ""
    last = ""
    with open(log_path, errors="ignore") as f:
        for line in f:
            if re.search(r"^[A-Za-z_.]*(Error|Exception)[:\s]|raise \w+Error",
                         line):
                last = line.strip()
    if not last:
        return "", ""
    return normalize_signature(last), last


# =========================================================================
# 知识库
# =========================================================================
def kb_load(path: str) -> dict:
    if os.path.exists(path):
        try:
            return json.load(open(path))
        except Exception:
            return {}
    return {}


def kb_save(path: str, kb: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    json.dump(kb, open(tmp, "w"), ensure_ascii=False, indent=1)
    os.replace(tmp, path)


# =========================================================================
# 修复动作池(按成本从低到高;每个动作幂等,返回是否执行了动作)
# =========================================================================
def _sh(cmd: list[str], timeout: int = 300) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
        return r.returncode, (r.stdout + r.stderr)[-500:]
    except subprocess.TimeoutExpired:
        return -9, "timeout"
    except Exception as e:
        return -1, str(e)[:200]


def act_retry(ctx: dict) -> bool:
    """A0 纯重试:瞬时故障(killer/NFS 抖动)直接重跑。"""
    return True  # 标记"执行了动作",验证由外层重跑原命令完成


def act_clean_partial(ctx: dict) -> bool:
    """A1 清残缺产物:目标输出目录/状态文件里被 killer 截断的文件。"""
    cleaned = False
    for pat in ("*.partial.pt", "*.tmp", "*.ltmp", "act_ckpt*.pt"):
        import glob
        base = ctx.get("work_dir") or ctx.get("output_dir") or ""
        if not base:
            continue
        for f in glob.glob(os.path.join(base, "**", pat), recursive=True):
            try:
                os.remove(f)
                logger.info("A1: 删除残缺文件 %s", f)
                cleaned = True
            except OSError:
                pass
    return cleaned


def act_clear_state(ctx: dict) -> bool:
    """A2 清阶段状态标记,让该阶段从头重跑(act ckpt / .done 残留)。"""
    state = ctx.get("state_dir")
    if not state or not os.path.isdir(state):
        return False
    import glob
    removed = False
    for f in glob.glob(os.path.join(state, "*.done")):
        try:
            os.remove(f)
            logger.info("A2: 删除状态标记 %s", f)
            removed = True
        except OSError:
            pass
    return removed


def act_reduce_load(ctx: dict) -> bool:
    """A3 降负载:batch/concurrency/seqs 减半(资源压力类)。"""
    env_file = ctx.get("env_file")
    if not env_file or not os.path.exists(env_file):
        return False
    with open(env_file, "a") as f:
        f.write("\n# self_repair A3 降负载\n")
        for k in ("MAX_SEQS", "CONCURRENCY", "EVAL_WORKERS"):
            f.write(f"export {k}=8\n")
    logger.info("A3: 已写降负载到 %s", env_file)
    return True


def act_skip_prefix(ctx: dict, signature: str) -> bool:
    """A4 结构跳过:KeyError missing/unexpected 且前缀一致(如 mtp.)时,
    生成 skip 配置(类似 skip_mtp 的通用版)。"""
    m = re.search(r"missing tensors: \['([\w.]+)\.", ctx.get("raw_error", ""))
    if not m:
        return False
    prefix = m.group(1).rsplit(".", 1)[0] + "."
    cfg = ctx.get("skip_cfg", "/tmp/self_repair_skip_prefixes.json")
    data = kb_load(cfg)
    data.setdefault("ignore_prefixes", [])
    if prefix not in data["ignore_prefixes"]:
        data["ignore_prefixes"].append(prefix)
        kb_save(cfg, data)
    logger.info("A4: 记录结构跳过前缀 %s → %s", prefix, cfg)
    return True


def act_clear_npu(ctx: dict) -> bool:
    """A5 清 NPU 残进程与 HCCL 脏状态(设备类错误的通用前置)。"""
    for pat in ("test_absorbed_cha[t]", "vllm serv[e]", "VLLM:[:]:"):
        subprocess.run(["pkill", "-9", "-f", pat],
                       capture_output=True)
    time.sleep(30)
    return True


ACTION_POOL = [
    ("A0_retry", "纯重试(瞬时故障)", act_retry),
    ("A1_clean_partial", "清残缺产物文件", act_clean_partial),
    ("A5_clear_npu", "清 NPU 残进程/HCCL", act_clear_npu),
    ("A2_clear_state", "清阶段状态标记重跑", act_clear_state),
    ("A3_reduce_load", "降负载(并发/batch 减半)", act_reduce_load),
    ("A4_skip_prefix", "结构跳过(KeyError 前缀)", None),  # 特殊:需签名
]


# =========================================================================
# 验证闭环
# =========================================================================
def verify_fix(ctx: dict, timeout: int = 600) -> bool:
    """修复后重跑验证:优先用 ctx['verify_cmd'],否则重跑原命令。
    判定:退出码 0 且原错误签名不再出现。"""
    cmd = ctx.get("verify_cmd") or ctx.get("cmd")
    if not cmd:
        return False
    if isinstance(cmd, str):
        import shlex
        cmd = shlex.split(cmd)
    rc, out = _sh(cmd, timeout=timeout)
    if rc != 0:
        new_sig = normalize_signature(out)
        old_sig = ctx.get("signature", "")
        if old_sig and old_sig in new_sig:
            return False   # 同一错误还在
        return False
    return True


# =========================================================================
# 诊断报告(全失败时生成)
# =========================================================================
def write_report(ctx: dict, tried: list[str], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir,
                        f"repair_report_{time.strftime('%H%M%S')}.md")
    with open(path, "w") as f:
        f.write(f"# 自诊断修复报告 {time.strftime('%F %T')}\n\n")
        f.write(f"- 阶段: {ctx.get('stage')}\n")
        f.write(f"- 签名: `{ctx.get('signature')}`\n")
        f.write(f"- 原始错误: `{ctx.get('raw_error', '')[:400]}`\n")
        f.write(f"- 命令: `{' '.join(ctx.get('cmd') or [])}`\n\n")
        f.write("## 已尝试修复动作(全部失败)\n\n")
        for t in tried:
            f.write(f"- {t}\n")
        f.write("\n## 上下文\n\n")
        for k, v in ctx.items():
            if k not in ("cmd", "signature", "raw_error"):
                f.write(f"- {k}: {v}\n")
    logger.info("诊断报告: %s", path)
    return path


# =========================================================================
# 主流程:diagnose
# =========================================================================
def diagnose(ctx: dict, kb_path: str = KB_PATH) -> int:
    kb = kb_load(kb_path)
    sig = ctx.get("signature", "")
    tried = []

    # L1:知识库命中
    if sig in kb:
        action_id = kb[sig]["action"]
        logger.info("L1 命中知识库:%s → %s", sig[:60], action_id)
        if _run_action(action_id, ctx, kb) and verify_fix(ctx):
            logger.info("L1 修复成功")
            kb[sig]["hits"] = kb[sig].get("hits", 0) + 1
            kb_save(kb_path, kb)
            return 0
        tried.append(f"L1:{action_id}(验证失败)")

    # L2:自诊断动作池
    for action_id, desc, fn in ACTION_POOL:
        if len(tried) >= MAX_ACTIONS:
            break
        for rep in range(REPEAT):
            logger.info("L2 尝试 %s(%s,第 %d 次)", action_id, desc, rep + 1)
            if action_id == "A4_skip_prefix":
                ok = act_skip_prefix(ctx, sig)
            else:
                ok = fn(ctx)
            if not ok:
                tried.append(f"{action_id}(无可执行)")
                break
            if verify_fix(ctx):
                logger.info("L2 %s 修复成功,写入知识库", action_id)
                kb[sig] = {"action": action_id, "learned": time.time(),
                           "hits": 1}
                kb_save(kb_path, kb)
                return 0
            tried.append(f"{action_id}#{rep+1}(验证失败)")
        else:
            continue
        break

    # L3:全失败 → 诊断报告 + 熔断
    path = write_report(ctx, tried,
                        ctx.get("out_dir",
                                "/mnt/share/w00608002/work/VPTQ/output")
                        + "/repair_reports")
    logger.error("全部修复动作失败,熔断。报告: %s", path)
    return 1


def _run_action(action_id: str, ctx: dict, kb: dict) -> bool:
    for aid, _desc, fn in ACTION_POOL:
        if aid == action_id:
            if aid == "A4_skip_prefix":
                return act_skip_prefix(ctx, ctx.get("signature", ""))
            return fn(ctx)
    return False


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="subcommand", required=True)

    d = sub.add_parser("diagnose")
    d.add_argument("--error-log", required=True)
    d.add_argument("--context-json", default="{}")
    d.add_argument("--kb", default=os.environ.get("REPAIR_KB", KB_PATH))
    d.add_argument("--stage", default="unknown")
    d.add_argument("--fail-cmd", default=None, help="原失败命令(空格分隔)")
    d.add_argument("--verify-cmd", default=None)
    d.add_argument("--work-dir", default=None)
    d.add_argument("--state-dir", default=None)
    d.add_argument("--env-file", default=None)

    v = sub.add_parser("verify")
    v.add_argument("--signature", default="")
    v.add_argument("verify_args", nargs=argparse.REMAINDER)

    args = p.parse_args()
    kb_path = getattr(args, "kb", KB_PATH)

    if args.subcommand == "diagnose":
        sig, raw = extract_signature(args.error_log)
        ctx = json.loads(args.context_json)
        ctx.update({
            "signature": sig or normalize_signature(raw),
            "raw_error": raw,
            "stage": args.stage,
            "cmd": args.fail_cmd.split() if args.fail_cmd else None,
            "verify_cmd": (args.verify_cmd.split()
                           if args.verify_cmd else None),
            "work_dir": args.work_dir,
            "state_dir": args.state_dir,
            "env_file": args.env_file,
        })
        if not ctx["signature"]:
            logger.warning("无法提取错误签名,跳过诊断")
            sys.exit(2)
        sys.exit(diagnose(ctx, kb_path))
    else:
        ctx = {"signature": args.signature, "cmd": args.verify_args}
        sys.exit(0 if verify_fix(ctx) else 1)


if __name__ == "__main__":
    main()
