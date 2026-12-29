#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# NOVA-style fake (simulated) KV-cache quantization for DeepSeek-V4 latent KV.
# Ported from the NOVA-KV paper codebase (SGLang fork): quantize-dequantize
# round-trip on the KV write path while storage stays BF16, so accuracy can be
# measured before any real low-bit pool exists. See docs/nova-integration.md.
#

from vllm_ascend.nova_kv.fake_quant import fake_quant_latent, maybe_fake_quant_kv
from vllm_ascend.nova_kv.vq import LatentCollector, VQCodebook

__all__ = ["fake_quant_latent", "maybe_fake_quant_kv", "LatentCollector", "VQCodebook"]
