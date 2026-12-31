# SPDX-License-Identifier: Apache-2.0
"""Fold Qwen4 hyperconnection operations after ATen decomposition."""

import operator

import torch
from torch import fx


def _fold_expert_add(node: fx.Node) -> None:
    # On a single device the reduction is an identity. Leave it in place
    # and postpone the add until HC loads the two expert outputs.
    reduce = node.args[1]
    if reduce.target == torch.ops.aten.reshape.default and len(reduce.users) == 1:
        reduce = reduce.args[0]
    if reduce.target != torch.ops.vllm.maybe_all_reduce_tensor_model_parallel.default or len(reduce.users) != 1:
        return
    add = reduce.args[0]
    if add.target != torch.ops.aten.add.Tensor or len(add.users) != 1 or add.kwargs:
        return
    shared, routed = add.args
    if shared.target != torch.ops.vllm.maybe_all_reduce_shared_expert.default or routed.target != operator.getitem:
        return
    # Only match both outputs of the same MoE invocation.
    first = shared.args[0]
    if (
        first.target != operator.getitem
        or first.args[0] != routed.args[0]
        or first.args[1] != 0
        or routed.args[1] != 1
        or first.args[0].target != torch.ops.vllm.moe_forward_shared.default
    ):
        return
    reduce.replace_input_with(add, shared)
    node.args = (*node.args, routed)
    node.graph.erase_node(add)


def _fold_hc_projection(mix: fx.Node) -> None:
    # Each gate consumes an unbiased projection of the scaled SiLU.
    norm, proj, planes = mix.args
    if planes != 4 or proj.target != torch.ops.vllm.unquantized_gemm.default or len(proj.users) != 1:
        return
    if len(proj.args) != 2 or proj.kwargs:
        return
    silu, weight = proj.args
    if silu.target != torch.ops.vllm.qwen4_exp_ascend_hc_silu.default or len(silu.users) != 1:
        return
    if silu.args[1] != planes:
        return
    mix.target = torch.ops.vllm.qwen4_hc_project_mix.default
    mix.args = (silu.args[0], norm, weight)
    mix.graph.erase_node(proj)
    mix.graph.erase_node(silu)


def _fold_row_gate(mul: fx.Node) -> None:
    x, sigmoid = mul.args
    if not isinstance(sigmoid, fx.Node) or sigmoid.target != torch.ops.aten.sigmoid.default or len(sigmoid.users) != 1:
        return
    logits = sigmoid.args[0]
    values, gate = x.meta["val"], logits.meta["val"]
    if (
        values.ndim == 2
        and 0 < values.shape[1] <= 4096
        and gate.shape == values.shape
        and gate.dtype == values.dtype == torch.bfloat16
        and values.is_contiguous()
        and gate.stride(1) == 1
    ):
        mul.target = torch.ops.vllm.ascend_apply_row_gate.default
        mul.args = (logits, x)
        mul.graph.erase_node(sigmoid)


def _select_row_quantization(node: fx.Node) -> None:
    # Keep smoothing and grouped quantization on the original path.
    if len(node.args) != 1 or node.kwargs.keys() - {"dst_type"}:
        return
    x = node.args[0].meta["val"]
    y = node.meta["val"][0]
    if x.ndim == 2 and x.dtype == torch.bfloat16 and y.dtype == torch.int8:
        node.target = torch.ops._C_ascend.quantize_rows.default
        node.kwargs = {}


def fuse_qwen4_inputs(gm: fx.GraphModule, example_inputs, config) -> None:
    for node in gm.graph.nodes:
        if node.target == torch.ops.vllm.qwen4_exp_ascend_hc_combine_norm.default:
            _fold_expert_add(node)
        elif node.target == torch.ops.vllm.qwen4_exp_ascend_hc_gate_mix.default:
            _fold_hc_projection(node)
        elif node.target == torch.ops.aten.mul.Tensor:
            _fold_row_gate(node)
        elif node.target == torch.ops.npu.npu_dynamic_quant.default:
            _select_row_quantization(node)
    gm.graph.lint()
    gm.recompile()
