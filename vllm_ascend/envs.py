#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# This file is mainly Adapted from vllm-project/vllm/vllm/envs.py
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import os
from collections.abc import Callable
from typing import Any

# The begin-* and end* here are used by the documentation generator
# to extract the used env vars.

# begin-env-vars-definition

env_variables: dict[str, Callable[[], Any]] = {
    # max compile thread number for package building. Usually, it is set to
    # the number of CPU cores. If not set, the default value is None, which
    # means all number of CPU cores will be used.
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # The build type of the package. It can be one of the following values:
    # Release, Debug, RelWithDebugInfo. If not set, the default value is Release.
    "CMAKE_BUILD_TYPE": lambda: os.getenv("CMAKE_BUILD_TYPE"),
    # Whether to compile custom kernels. If not set, the default value is True.
    # If set to False, the custom kernels will not be compiled.
    # This configuration option should only be set to False when running UT
    # scenarios in an environment without an NPU. Do not set it to False in
    # other scenarios.
    "COMPILE_CUSTOM_KERNELS": lambda: bool(int(os.getenv("COMPILE_CUSTOM_KERNELS", "1"))),
    # The CXX compiler used for compiling the package. If not set, the default
    # value is None, which means the system default CXX compiler will be used.
    "CXX_COMPILER": lambda: os.getenv("CXX_COMPILER", None),
    # The C compiler used for compiling the package. If not set, the default
    # value is None, which means the system default C compiler will be used.
    "C_COMPILER": lambda: os.getenv("C_COMPILER", None),
    # The version of the Ascend chip. It's used for package building.
    # If not set, we will query chip info through `npu-smi`.
    # Please make sure that the version is correct.
    "SOC_VERSION": lambda: os.getenv("SOC_VERSION", None),
    # If set, vllm-ascend will print verbose logs during compilation
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
    # The home path for CANN toolkit. If not set, the default value is
    # /usr/local/Ascend/ascend-toolkit/latest
    "ASCEND_HOME_PATH": lambda: os.getenv("ASCEND_HOME_PATH", None),
    # The path for HCCL library, it's used by pyhccl communicator backend. If
    # not set, the default value is libhccl.so.
    "HCCL_SO_PATH": lambda: os.getenv("HCCL_SO_PATH", None),
    # The version of vllm is installed. This value is used for developers who
    # installed vllm from source locally. In this case, the version of vllm is
    # usually changed. For example, if the version of vllm is "0.9.0", but when
    # it's installed from source, the version of vllm is usually set to "0.9.1".
    # In this case, developers need to set this value to "0.9.0" to make sure
    # that the correct package is installed.
    "VLLM_VERSION": lambda: os.getenv("VLLM_VERSION", None),
    # Whether to anbale dynamic EPLB
    "DYNAMIC_EPLB": lambda: os.getenv("DYNAMIC_EPLB", "false").lower(),
    # Control the aclrtMemcpyBatchAsync compile path for KV cache offloading.
    # "1": force enable, "0": force disable, None: auto-detect from CANN headers.
    "VLLM_ASCEND_ENABLE_BATCH_MEMCPY": lambda: os.getenv("VLLM_ASCEND_ENABLE_BATCH_MEMCPY", None),
    # NOVA-style fake (simulated) KV-cache quantization on the DeepSeek-V4
    # latent KV write path (quantize-dequantize round-trip, BF16 storage).
    "VLLM_ASCEND_NOVA_FAKE_QUANT": lambda: bool(int(os.getenv("VLLM_ASCEND_NOVA_FAKE_QUANT", "0"))),
    # Bit width: "2" / "3" / "4" / "8" (INT asymmetric min-max) or
    # "fp8_e4m3" / "fp8_e5m2" (FP8 round-trip).
    "VLLM_ASCEND_NOVA_BITS": lambda: os.getenv("VLLM_ASCEND_NOVA_BITS", "2"),
    # Coordinates per scale group; 0 = one scale per whole latent row
    # (NOVA's per-row V tier semantics).
    "VLLM_ASCEND_NOVA_GROUP_SIZE": lambda: int(os.getenv("VLLM_ASCEND_NOVA_GROUP_SIZE", "0")),
    # Percentile clip ratio before scaling; 1.0 disables (NOVA uses ~0.92-0.96
    # with calibration; clip involves a sort, avoid it under cudagraph capture).
    "VLLM_ASCEND_NOVA_CLIP_RATIO": lambda: float(os.getenv("VLLM_ASCEND_NOVA_CLIP_RATIO", "1.0")),
    # Rotate with the Sylvester Hadamard of the latent size before quantizing
    # (QuaRot-style zero-calibration rotation).
    "VLLM_ASCEND_NOVA_HADAMARD": lambda: bool(int(os.getenv("VLLM_ASCEND_NOVA_HADAMARD", "1"))),
    # "all": quantize every latent KV write (SWA + compressed index KV);
    # "swa": only the 3-D [T, 1, head_dim] SWA latent writes;
    # "compress": only the 2-D compressed index KV writes (SWA main KV stays BF16).
    "VLLM_ASCEND_NOVA_SCOPE": lambda: os.getenv("VLLM_ASCEND_NOVA_SCOPE", "all"),
    # Log every distinct cache-tensor write shape once (tier identification).
    "VLLM_ASCEND_NOVA_DEBUG": lambda: bool(int(os.getenv("VLLM_ASCEND_NOVA_DEBUG", "0"))),
    # NOVA group-VQ tier (set BITS="vq"): path to the codebook trained by
    # `python3 -m vllm_ascend.nova_kv.train_vq` from collected latents.
    "VLLM_ASCEND_NOVA_VQ_CODEBOOK": lambda: os.getenv("VLLM_ASCEND_NOVA_VQ_CODEBOOK", None),
    # Collect per-layer latents on the KV write path (calibration for VQ);
    # writes <dump_dir>/latent_<ordinal>.pt, then train offline.
    "VLLM_ASCEND_NOVA_VQ_COLLECT": lambda: bool(int(os.getenv("VLLM_ASCEND_NOVA_VQ_COLLECT", "0"))),
    "VLLM_ASCEND_NOVA_VQ_DUMP_DIR": lambda: os.getenv("VLLM_ASCEND_NOVA_VQ_DUMP_DIR", "/home/w00608002/weight/nova_vq"),
}

# end-env-vars-definition


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in env_variables:
        return env_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(env_variables.keys())
