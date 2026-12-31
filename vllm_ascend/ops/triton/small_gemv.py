# SPDX-License-Identifier: Apache-2.0
"""Small BF16 projections with FP32 products and accumulation."""

import torch
import torch_npu
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ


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


def supports_packed_projection(k: int, n: int) -> bool:
    # Each K step contains 1024 BF16 values and the DMA stride is 16-bit.
    return (
        0 < k <= 65535
        and k % 1024 == 0
        and n >= 128
        and n % 16 == 0
        and hasattr(torch.ops._C_ascend, "narrow_projection")
    )


def pack_projection_weight(layer: torch.nn.Module) -> None:
    weight = layer.weight
    if weight.dtype != torch.bfloat16 or weight.ndim != 2 or not weight.is_contiguous():
        return
    n, k = weight.shape
    if supports_packed_projection(k, n) and torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_ND:
        weight.data = torch_npu.npu_format_cast(weight.data.t().contiguous(), ACL_FORMAT_FRACTAL_NZ).t()


def small_bf16_projection(x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    rows, hidden_size = x.shape
    output_size = weight.shape[0]
    # pack_projection_weight produces a transposed NZ view. The C++ adapter
    # owns its grid selection and delegates larger grids to the native GEMM.
    if weight.stride(0) == 1 and hasattr(torch.ops._C_ascend, "narrow_projection"):
        return torch.ops._C_ascend.narrow_projection(x, weight, out_dtype == torch.float32)

    init_device_properties_triton()
    # BF16 weights and two FP32 temporaries fit in UB for 16K elements.
    # Limit repeated weight reads to a few waves. FP32 output has a
    # higher crossover than a conventional BF16 linear on Cube.
    width = triton.next_power_of_2(max(1, hidden_size))
    columns = min(32, 16384 // width)
    waves = 3 if out_dtype == torch.float32 else 2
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


GATE_TILE_ELEMENTS = 8192


@triton.jit
def _dequant_gate_kernel(x, weight, accum, scales, tokens, out, rows, WIDTH: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, WIDTH)
    offsets = row[:, None] * WIDTH + col[None, :]
    valid = row < rows
    values = tl.load(x + offsets, valid[:, None], 0.0).to(tl.float32)
    w = tl.load(weight + col).to(tl.float32)
    channels = tl.load(scales + col).to(tl.float32)
    gain = tl.load(tokens + row, valid, 0.0)
    result = tl.load(accum + offsets, valid[:, None], 0).to(tl.float32)
    # Keep the linear, down projection and sigmoid BF16 boundaries.
    score = tl.sum(values * w[None, :], axis=1).to(tl.bfloat16)
    projected = (result * (channels[None, :] * gain[:, None])).to(tl.bfloat16)
    gate = tl.sigmoid(score.to(tl.float32)).to(tl.bfloat16)
    tl.store(out + offsets, projected * gate[:, None], valid[:, None])


def dequant_gate(
    x: torch.Tensor, weight: torch.Tensor, accum: torch.Tensor, scales: torch.Tensor, tokens: torch.Tensor
) -> torch.Tensor:
    rows, width = x.shape
    # Reuse the gate vector across rows. Each of the FP32 tiles occupies
    # at most 32 KiB of unified buffer.
    block_rows = GATE_TILE_ELEMENTS // width
    output = torch.empty_like(x)
    _dequant_gate_kernel[(triton.cdiv(rows, block_rows),)](
        x, weight, accum, scales, tokens, output, rows, width, block_rows
    )
    return output


@triton.jit
def _row_gate(logits, x, output, stride, SCALAR: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    offsets = row * WIDTH + cols
    if SCALAR:
        # Keep the gate as a tensor so BF16 rounding survives the broadcast.
        score = tl.load(logits + row * stride + tl.arange(0, 1)).to(tl.float32)
    else:
        score = tl.load(logits + row * stride + cols, cols < WIDTH, other=0.0).to(tl.float32)
    values = tl.load(x + offsets, cols < WIDTH, other=0.0)
    gate = tl.sigmoid(score).to(logits.dtype.element_ty)
    tl.store(output + offsets, values * gate, cols < WIDTH)


def apply_row_gate(logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    rows, width = x.shape
    output = torch.empty_like(x)
    if rows:
        _row_gate[(rows,)](
            logits, x, output, logits.stride(0), logits.size(1) == 1, width, triton.next_power_of_2(width)
        )
    return output


direct_register_custom_op(
    op_name="ascend_apply_row_gate",
    op_func=apply_row_gate,
    fake_impl=lambda logits, x: torch.empty_like(x),
    mutates_args=[],
)
