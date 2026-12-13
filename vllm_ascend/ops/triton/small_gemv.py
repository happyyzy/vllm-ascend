# SPDX-License-Identifier: Apache-2.0
"""Small BF16 projections with FP32 products and accumulation."""

import torch
import torch_npu
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND


@triton.jit
def _small_bf16_gemv(x, weight, logits, stride, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    hidden = tl.arange(0, BK)
    values = tl.load(x + row * stride + hidden, hidden < K, other=0.0).to(tl.float32)
    weights = tl.load(
        weight + cols[:, None] * K + hidden[None, :],
        (cols[:, None] < N) & (hidden[None, :] < K),
        other=0.0,
    ).to(tl.float32)
    scores = tl.sum(weights * values[None, :], axis=1)
    tl.store(logits + row * N + cols, scores, cols < N)


def small_bf16_projection(x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    rows, hidden_size = x.shape
    output_size = weight.shape[0]
    # BF16 weights and two FP32 temporaries fit in UB for 16K elements.
    # Limit repeated weight reads to a few waves. FP32 output has a
    # higher crossover than a conventional BF16 linear on Cube.
    width = triton.next_power_of_2(max(1, hidden_size))
    columns = min(32, 16384 // width)
    waves = 3 if out_dtype == torch.float32 else 2
    init_device_properties_triton()
    if (
        columns >= 4
        and 0 < rows < 16
        and rows * triton.cdiv(output_size, columns) <= waves * get_vectorcore_num()
        and output_size > 0
        and weight.shape == (output_size, hidden_size)
        and x.stride(-1) == 1
        and weight.is_contiguous()
        and torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_ND
        and torch_npu.get_npu_format(x) == ACL_FORMAT_FRACTAL_ND
    ):
        output = torch.empty((rows, output_size), dtype=out_dtype, device=x.device)
        _small_bf16_gemv[(rows, triton.cdiv(output_size, columns))](
            x, weight, output, x.stride(0), output_size, hidden_size, columns, width
        )
        return output
    if out_dtype == torch.float32:
        return torch.mm(x, weight.t(), out_dtype=torch.float32)
    return torch.nn.functional.linear(x, weight)
