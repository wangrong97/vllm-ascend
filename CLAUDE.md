# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

IMPORTANT: Ensure you've thoroughly reviewed the [AGENTS.md](AGENTS.md) file before beginning any work. It covers the strict review requirements (patches, model-runner changes, new env vars), NPU performance rules, and commit/PR conventions summarized below.

## Commands

### Setup

```bash
pip install -e .                      # editable install; builds csrc/ via CMake (skip with COMPILE_CUSTOM_KERNELS=0)
pip install -r requirements-dev.txt   # test deps
pip install -r requirements-lint.txt  # pre-commit, mypy
```

- On machines without NPU drivers, `npu-smi` auto-detection fails: `export SOC_VERSION=ascend910b1` (or `ascend910_9391` / `ascend310p1` / Ascend 950 variants) before installing, and set `LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/Ascend/ascend-toolkit/latest/$(uname -m)-linux/devlib`.
- Upstream vLLM is a separate checkout installed alongside (for CPU UT: `VLLM_TARGET_DEVICE=empty pip install .` inside the vllm repo, then `pip uninstall -y triton`).
- `MAX_JOBS` caps CMake compile parallelism.

### Lint / format

```bash
bash format.sh          # pre-commit run --all-files (local: ruff, codespell, clang-format, shellcheck, custom tools/ checks)
bash format.sh ci       # CI mode -- required before pushing; also runs markdownlint on all file types (re-add files if it modifies them)
ruff check vllm_ascend/ && ruff format --check vllm_ascend/   # quick Python check (line length 120, config in pyproject.toml)
```

### Tests

```bash
# Unit tests — MUST run on CPU (device calls mocked); unittest-style classes
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut
pytest -sv tests/ut/ops/test_prepare_finalize.py::test_prepare_inputs   # single test

# E2E tests — require actual NPU hardware
VLLM_USE_MODELSCOPE=true pytest -sv tests/e2e/pull_request/one_card/test_qwen3_0_6b.py
VLLM_USE_MODELSCOPE=true pytest -sv tests/e2e/pull_request/one_card/test_qwen3_0_6b.py::test_dense_default_full_and_piecewise_graph

# Nightly model tests are YAML-driven
export CONFIG_YAML_PATH=Qwen3-32B.yaml
VLLM_USE_MODELSCOPE=true pytest -sv tests/e2e/nightly/single_node/models/scripts/test_single_node.py

# Doctests / docs linkcheck
tests/e2e/run_doctests.sh
make -C docs linkcheck SPHINXOPTS="-W --keep-going"
```

Test-placement conventions (CI routing is by directory, not decorators):

- UT file paths mirror source: `vllm_ascend/worker/worker.py` → `tests/ut/worker/test_worker.py`.
- `tests/ut/<module>/` runs on CPU; NPU-specific UTs go in `tests/ut/<module>/{a2,a2_2,a3_2,a3_4,310p}/` subdirs.
- E2E PR tests go under `tests/e2e/pull_request/{one,two,four,eight}_card/`; CI picks them up automatically (routing metadata in `.github/workflows/scripts/test_config.yaml`).
- Preview CI routing locally: `python3 .github/workflows/scripts/select_tests.py --explicit-e2e-tests <path>`.

### Commits / PRs

- Conventional Commits with mandatory sign-off: `git commit -s -m "feat(npu): ..."`.
- PR title: `[Type][Module] Description` (e.g. `[BugFix][Worker] ...`); PRs come from forks, follow `.github/PULL_REQUEST_TEMPLATE.md`.

## Architecture

vllm-ascend is a **vLLM hardware plugin**, not a fork — it plugs into upstream vLLM via entry points declared in `setup.py`:

- `vllm.platform_plugins` → `vllm_ascend:register` → returns `vllm_ascend.platform.NPUPlatform` (the central integration class).
- `vllm.general_plugins` → kv connector, model loader, service profiling, and model registration hooks (see `vllm_ascend/__init__.py`).

### Key pieces

- **`vllm_ascend/platform.py`** — `NPUPlatform` (`device_type = "npu"`): device detection, `check_and_update_config()` rewrites the vLLM config (model/parallel/cache/attention-backend) for NPU, and selects attention backends. Per-SOC capabilities (attention backend family, quantization family) come from `vllm_ascend/device/hardware_profile.py`.
- **Patching layer** (`vllm_ascend/patch/`, strict architectural review required):
  - `patch/platform/` — process-wide patches of upstream vLLM code, applied early from the plugin entry points via `adapt_patch(is_global_patch=True)` in `vllm_ascend/__init__.py` (they must also take effect in engine-core subprocesses).
  - `patch/worker/` — worker-process patches, typically replacing an upstream model's `forward` (e.g. `patch_deepseek_v2.py`).
  - Preferred order: patch upstream → inherit/compose (e.g. `NPUModelRunner`, `AscendSampler`, `AclGraphManager`) → contribute upstream. Do **not** add model files unless the architecture is NPU-only; NPU-only models live in `vllm_ascend/models/` and are registered via `ModelRegistry.register_model` in `models/__init__.py`.
- **Model runners**: `worker/model_runner_v1.py` (vLLM v1 `NPUModelRunner`), `worker/v2/model_runner.py` (experimental v2 — see `worker/v2/README.md` for known gaps), and `_310p/` (separate tree for Ascend 310P inference chips).
- **Attention backends**: `vllm_ascend/attention/` (`fa3_v1.py`, `mla_v1.py`, `dsa_v1.py`, `sfa_v1.py`, `sparse_flash_mla.py`, ...).
- **Custom kernels**: Python wrappers in `vllm_ascend/ops/` (`register_custom_ops.py`); C++/AscendC sources in `csrc/` compiled into the `vllm_ascend_C` extension by CMake, plus ACLNN custom ops built by `csrc/build_aclnn.sh` into `vllm_ascend/_cann_ops_custom/`. Loading is lazy (`bootstrap_custom_op_env` / `vllm_ascend_C` import guards in `utils.py`).
- **Environment variables**: all must be registered centrally in `vllm_ascend/envs.py` (dict with docs + defaults, `VLLM_ASCEND_*` naming); reference them via `from vllm_ascend import envs`, never hardcode names.
- **`vllm_ascend/ascend_config.py`** — `AscendConfig` parses the user-facing `--additional_config` JSON (e.g. `enable_cpu_binding`, torchair/eplb settings).
- **`vllm_ascend/distributed/`** — HCCL communicator setup, EPLB (expert parallel load balancer), `kv_transfer/` (PD-disaggregation KV connectors) and `weight_transfer/`.

### NPU performance rules (from AGENTS.md)

- `tensor.item()` on a device tensor forces an NPU→CPU sync and blocks `AsyncScheduler` — keep values on device, batch syncs, or use device-side ops.
- Avoid CPU-NPU transfers in hot paths; prefer in-place ops (`x.add_()`).

## Local deployment (this machine, verified 2026-10-29)

`bash run.sh` serves DeepSeek-V4-Flash-0731-w8a8 (local copy in `/home/w00608002/weight/`; NFS source `/mnt/pipeline-data/y00951165/models/...`) on **physical NPUs 8–15** (0–7 run other jobs) at `localhost:9000`, served name `dsv4`. Logs go to `log/vllm_<ts>.log`; verify the service with `bash prompt.sh`.

- **Never select cards via `ASCEND_RT_VISIBLE_DEVICES` on this host** — the logical→physical remapping breaks extra HCCL communicator init (`ra init failed`, error 19) with CANN 9.1.0 + torch_npu 2.10.0.post4. Use `--device-ids` (physical passthrough) as run.sh does; same rule applies to plain torch scripts (`set_device(rank + offset)`).
- This checkpoint's MTP is **dspark-shaped** (weights `mtp.0.main_proj.*`, config `dspark_block_size=5`): only `method: dspark` with `num_speculative_tokens >= 5` can load it; `mtp`/`deepseek_mtp` fail with `KeyError: 'mtp.0.head.weight'`. Spec decode is currently **disabled** in run.sh — dspark adds ~4.5 GiB fixed KV overhead that doesn't fit on 64GB cards next to the weights. Current working ceiling: `max-model-len 46080` @ mem-util 0.92 (`batched-tokens 4096`); mem-util ≥ 0.95 fails the startup free-memory check (3.4GB driver baseline per card).
- This vllm-ascend build does not support PCP (`--prefill-context-parallel-size` must be 1), and upstream validation rejects `indexer_kv_dtype int8`.
- **After any failed or killed launch, ~51.6GB per card stays leaked** under host-side PIDs. Find them with `npu-smi info -t proc-mem -i <n>` and have the host admin `kill -9` them before relaunching, otherwise the next start dies at the free-memory check.
