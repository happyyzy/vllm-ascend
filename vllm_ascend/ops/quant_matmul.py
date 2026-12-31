# SPDX-License-Identifier: Apache-2.0
"""Per-channel INT8 projections with resident activation rows on A2."""

import torch
import torch_npu


def quant_matmul(x, weight, scale, *, pertoken_scale, bias, output_dtype, shared=False):
    # Shape, layout and UB limits are decided by the operator at execution
    # time, including dynamic prefill rows in a compiled graph.
    if (
        x.device.type == "npu"
        and bias is None
        and x.ndim == weight.ndim == 2
        and x.dtype == weight.dtype == torch.int8
        and output_dtype == (torch.int32 if pertoken_scale is None else torch.bfloat16)
        and hasattr(torch.ops._C_ascend, "int8_projection")
    ):
        return torch.ops._C_ascend.int8_projection(x, weight, scale, pertoken_scale, shared)
    return torch_npu.npu_quant_matmul(
        x, weight, scale, pertoken_scale=pertoken_scale, bias=bias, output_dtype=output_dtype
    )
