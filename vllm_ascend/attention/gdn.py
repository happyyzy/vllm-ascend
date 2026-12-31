#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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

from functools import lru_cache, wraps
from inspect import signature

import torch
import torch_npu
from fla_npu.ops.ascendc import (
    causal_conv1d_fn,
    causal_conv1d_update,
    recurrent_gated_delta_rule,
)
from torch import nn
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.model_executor.utils import replace_parameter
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import fused_recurrent_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
from vllm.triton_utils import triton
from vllm.v1.attention.backend import AttentionBackend, AttentionMetadata  # type: ignore
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend.attention.gdn_attn_builder import AscendGDNFusedAttentionBackend, AscendGDNPCPBackend
from vllm_ascend.attention.gdn_recoverssm_metadata import AscendGDNRecoverSSMAttentionBackend
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    get_current_hardware_profile,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import record_attention_compute_start
from vllm_ascend.ops.gdn_checkpoint import ensure_gdn_checkpoint_workspace, run_gdn_checkpoint_prefill
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule
from vllm_ascend.ops.triton.fla.fused_qkvzba_split_reshape import fused_qkvzba_split_reshape_cat
from vllm_ascend.ops.triton.fla.utils import clear_ssm_states
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify
from vllm_ascend.ops.triton.mamba.causal_conv1d import causal_conv1d_update_varlen, extract_last_width
from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states, scatter_ssm_states_
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


def _project_gdn_inputs(
    layer: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return QKV, output gate and the two recurrent gates in head order."""
    if hasattr(layer, "in_proj_qkv"):
        qkv, _ = layer.in_proj_qkv(x)
        ba, _ = layer.in_proj_ba(x)
        z, _ = layer.in_proj_z(x)
    else:
        qkvz, _ = layer.in_proj_qkvz(x)
        ba, _ = layer.in_proj_ba(x)
        if layer.gqa_interleaved_layout:
            return fused_qkvzba_split_reshape_cat(
                qkvz,
                ba,
                triton.cdiv(layer.num_k_heads, layer.tp_size),
                triton.cdiv(layer.num_v_heads, layer.tp_size),
                layer.head_k_dim,
                layer.head_v_dim,
            )
        qkv_size = (layer.key_dim * 2 + layer.value_dim) // layer.tp_size
        qkv, z = qkvz.split([qkv_size, layer.value_dim // layer.tp_size], dim=-1)

    b, a = layer._split_ba_for_tp(ba)
    return qkv, z.reshape(z.size(0), -1, layer.head_v_dim), b.contiguous(), a.contiguous()


def _supports_packed_gdn(layer: nn.Module) -> bool:
    """Check the packed QKVZ and recurrent layout before graph capture."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_ascend.quantization.methods.w8a8 import AscendW8A8DynamicLinearMethod

    if hasattr(layer, "in_proj_qkv") or layer.gqa_interleaved_layout:
        return False

    ba = layer.in_proj_ba
    projection = layer.in_proj_qkvz.quant_method
    return (
        layer.tp_size == 1
        and hasattr(layer, "_recurrent_dt_bias_fp32")
        and layer.A_log.dtype == torch.float32
        and layer.vllm_config.lora_config is None
        and hasattr(torch.ops._C_ascend, "gdn_decode")
        and (
            type(getattr(projection, "quant_method", None)) is AscendW8A8DynamicLinearMethod
            or isinstance(projection, UnquantizedLinearMethod)
        )
        and (layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim) == (16, 32, 128, 128)
        and layer.norm.norm_before_gate
        and layer.norm.activation in ("sigmoid", "silu")
        and layer.activation
        and layer.conv1d.bias is None
        and layer.conv_kernel_size == 4
        and ba.bias is None
        and ba.weight.dtype == layer.norm.weight.dtype == torch.bfloat16
    )


_PACKED_CONV_WEIGHT_NAME = "ascend_conv1d_weight"


@lru_cache(maxsize=1)
def _get_fla_gdn_prefill_op():
    # FLA availability is independent of chunk32 hardware support.
    try:
        from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd  # type: ignore[import-not-found]
    except ImportError:
        return None
    return chunk_gated_delta_rule_fwd


def _get_base_conv1d(layer: nn.Module) -> nn.Module:
    """Return the convolution module owning the base weight.

    LoRA replaces ``conv1d`` with a wrapper while retaining the original
    linear layer in ``base_layer``. The packed parameter must stay on that base
    module so layerwise reload materializes source and derived state together.
    """
    conv1d = layer.conv1d
    return getattr(conv1d, "base_layer", conv1d)


@torch.no_grad()
def _pack_conv_weights(conv1d: nn.Module) -> None:
    """Pack ``[D, 1, W]`` weights into the kernel's ``[W, D]`` layout."""
    source_weight = conv1d.weight
    if source_weight.is_meta:
        return

    packed_param = conv1d.get_parameter(_PACKED_CONV_WEIGHT_NAME)
    packed_weight = (
        source_weight.view(source_weight.size(0), source_weight.size(2))
        .transpose(0, 1)
        .to(device=packed_param.device, dtype=packed_param.dtype)
        .contiguous()
    )
    # replace_parameter preserves the parameter object on both supported versions.
    replace_parameter(
        conv1d,
        _PACKED_CONV_WEIGHT_NAME,
        packed_weight,
    )


@torch.no_grad()
def _refresh_recurrent_gate_bias(layer: nn.Module) -> None:
    """Refresh the FP32 gate constant after loading, never during decode."""
    bias = getattr(layer, "_recurrent_dt_bias_fp32", None)
    if bias is not None and not layer.dt_bias.is_meta:
        if bias.device != layer.dt_bias.device or bias.shape != layer.dt_bias.shape:
            # Initial loading may materialize meta weights or replace them with PCP shards.
            # Same-device, same-shape reloads keep graph-captured buffer addresses.
            bias = torch.empty_like(layer.dt_bias, dtype=torch.float32)
            layer._recurrent_dt_bias_fp32 = bias
        bias.copy_(layer.dt_bias)


def refresh_recurrent_gate_biases(model: nn.Module) -> None:
    """Refresh derived gate constants after a completed weight update.

    Copy into the existing buffers to preserve addresses captured by NPU graphs.
    Kernel-format reloads bypass the per-layer postprocessing hook.
    """
    for layer in model.modules():
        _refresh_recurrent_gate_bias(layer)


def initialize_packed_conv_weight(layer: nn.Module) -> None:
    """Register the packed weight and repack it after every source load."""
    conv1d = _get_base_conv1d(layer)
    source_weight = conv1d.weight
    if _PACKED_CONV_WEIGHT_NAME not in conv1d._parameters:
        conv1d.register_parameter(
            _PACKED_CONV_WEIGHT_NAME,
            nn.Parameter(
                torch.empty(
                    source_weight.size(2),
                    source_weight.size(0),
                    dtype=layer.model_config.dtype,
                    device=source_weight.device,
                ),
                requires_grad=False,
            ),
        )

    if (
        isinstance(layer, nn.Module)
        and getattr(layer, "head_k_dim", None) == 128
        and getattr(layer, "head_v_dim", None) == 128
        and get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_RECURRENT_FUSION)
        and not hasattr(layer, "_recurrent_dt_bias_fp32")
    ):
        # TODO: Add recurrentGDN API support for BF16 self.dt_bias so the original
        # parameter can be passed directly without this derived FP32 buffer.
        layer.register_buffer(
            "_recurrent_dt_bias_fp32",
            torch.empty_like(layer.dt_bias, dtype=torch.float32),
            persistent=False,
        )

    quant_method = getattr(conv1d, "quant_method", None)
    if quant_method is None:
        return
    process_weights_after_loading = getattr(quant_method, "process_weights_after_loading", None)
    if process_weights_after_loading is None:
        return

    @wraps(process_weights_after_loading)
    def process_weights_and_pack(*args, **kwargs):
        result = process_weights_after_loading(*args, **kwargs)
        _pack_conv_weights(conv1d)
        _refresh_recurrent_gate_bias(layer)
        return result

    quant_method.process_weights_after_loading = process_weights_and_pack


def _get_packed_conv_weights(layer: nn.Module) -> torch.Tensor:
    """Return the registered, kernel-layout convolution parameter."""
    return _get_base_conv1d(layer).get_parameter(_PACKED_CONV_WEIGHT_NAME)


def shard_gdn_heads_over_pcp(layer: nn.Module, parallel_config) -> None:
    """Configure the Qwen4Exp GDN layer before checkpoint weights are loaded."""
    from vllm.model_executor.layers.mamba.mamba_mixer2 import mamba_v2_sharded_weight_loader

    from vllm_ascend.ops.head_parallel import (
        HeadParallelColumnLinear,
        HeadParallelMergedColumnLinear,
        HeadParallelRowLinear,
        get_head_parallel_rank,
        get_head_parallel_size,
    )

    layer.tp_size = get_head_parallel_size(parallel_config)
    layer.tp_rank = get_head_parallel_rank()
    prefix = layer.prefix
    qkv_sizes = [layer.key_dim, layer.key_dim, layer.value_dim]
    layer.conv1d = HeadParallelColumnLinear(
        layer.conv_kernel_size, sum(qkv_sizes), bias=False, prefix=f"{prefix}.conv1d"
    )
    layer.conv1d.weight.data = layer.conv1d.weight.data.unsqueeze(1)
    layer.conv1d.weight.weight_loader = mamba_v2_sharded_weight_loader(
        [(size, 0, False) for size in qkv_sizes], layer.tp_size, layer.tp_rank
    )
    initialize_packed_conv_weight(layer)
    layer.in_proj_qkvz = HeadParallelMergedColumnLinear(
        layer.hidden_size,
        [*qkv_sizes, layer.value_dim],
        bias=False,
        quant_config=layer.quant_config,
        prefix=f"{prefix}.in_proj_qkvz",
    )
    layer.in_proj_ba = HeadParallelMergedColumnLinear(
        layer.hidden_size,
        [layer.num_v_heads] * 2,
        bias=False,
        quant_config=layer.quant_config,
        prefix=f"{prefix}.in_proj_ba",
    )
    loader = mamba_v2_sharded_weight_loader([(layer.num_v_heads, 0, False)], layer.tp_size, layer.tp_rank)
    local_heads = layer.num_v_heads // layer.tp_size
    for name in ("dt_bias", "A_log"):
        param = nn.Parameter(getattr(layer, name).new_empty(local_heads))
        param.weight_loader = loader
        setattr(layer, name, param)
    layer.out_proj = HeadParallelRowLinear(
        layer.value_dim,
        layer.hidden_size,
        bias=False,
        input_is_parallel=True,
        reduce_results=layer.out_proj.reduce_results,
        quant_config=layer.quant_config,
        prefix=f"{prefix}.out_proj",
    )


def _normalize_causal_cache_indices(cache_indices: torch.Tensor) -> torch.Tensor:
    """Normalize 1D or 2D GDN cache indices to one index per request."""
    if cache_indices.dim() == 1:
        return cache_indices.contiguous()
    if cache_indices.dim() == 2:
        return cache_indices[:, 0].contiguous()
    raise ValueError(f"GDN causal cache_indices must be 1D or 2D, got shape={tuple(cache_indices.shape)}")


@lru_cache(maxsize=1)
def _supports_fused_recurrent_gdn() -> bool:
    """Probe the installed FLA API once, without reading NPU tensor values."""
    if not get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_RECURRENT_FUSION):
        return False
    required = {"use_qk_l2norm_in_kernel", "use_gate_in_kernel", "use_beta_sigmoid_in_kernel", "A_log", "dt_bias"}
    # Hybrid wheels retain the old public wrapper signature while dispatching
    # to the new stable backend. Inspect that selected backend once.
    try:
        from fla_npu.ops import ascendc

        resolver = getattr(ascendc, "_get_direct_op", None)
        op = resolver("npu_recurrent_gated_delta_rule") if resolver is not None else recurrent_gated_delta_rule
        return callable(op) and required.issubset(signature(op).parameters)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        # An unavailable or uninspectable optional API must not enable fusion.
        return False


def _flatten_recurrent_state_indices(
    state_indices: torch.Tensor,
    total_tokens: int,
    query_start_loc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce state indices to exactly one entry per recurrent token.

    ``torch_npu.npu_recurrent_gated_delta_rule`` requires
    ``len(ssm_state_indices) == T`` where T is the number of q/k/v rows.
    Block-table-derived index tensors carry one entry per request row, which
    also covers FIA/graph padding rows and requests scheduled with zero
    tokens, while speculative rows carry one entry per draft slot, including
    slots left unused when a sequence capped at max_model_len carries fewer
    than ``num_spec + 1`` query tokens. 1D indices follow the live-rows-first
    convention; 2D indices keep the first ``query_len`` slots of each row.
    """
    if state_indices.ndim == 1:
        # Plain slice: zero device work. The block-table column view is
        # strided and the kernel accepted strided input here before the fix,
        # so forcing contiguity would add a per-layer copy on the hot path.
        return state_indices[:total_tokens]
    num_seqs, num_slots = state_indices.shape
    if total_tokens == num_seqs * num_slots:
        return state_indices.reshape(-1).contiguous()
    if query_start_loc is None:
        raise ValueError("query_start_loc is required to flatten non-uniform speculative state indices")
    # Variable-length speculative sequences: map each token to its
    # (sequence, slot) pair on device. The output length is host-known
    # (total_tokens), so this path stays sync-free, unlike masked_select or
    # a CPU compaction whose output shape depends on device data.
    qsl = query_start_loc[: num_seqs + 1]
    lens = (qsl[1:] - qsl[:-1]).clamp_(min=0, max=num_slots)
    bounds = lens.cumsum(0)
    starts = bounds - lens
    token_ids = torch.arange(total_tokens, device=state_indices.device, dtype=qsl.dtype)
    seq_ids = torch.searchsorted(bounds, token_ids, right=True).clamp_(max=num_seqs - 1)
    slot_ids = (token_ids - starts[seq_ids]).clamp_(min=0, max=num_slots - 1)
    return state_indices[seq_ids, slot_ids].contiguous()


_MAX_RECURRENT_GDN_DMA_GAP_BYTES = (1 << 32) - 1


def _split_head_first_conv_output(
    output: torch.Tensor, num_k_heads: int, num_v_heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expose FLA's [H, T, D] convolution output as sequence-major Q/K/V.

    Keep the common attention interface [1, T, H, D] for mixed batches,
    the A5 BSND kernel, and fallback backends. These are views, not copies.
    """
    q, k, v = output.split((num_k_heads, num_k_heads, num_v_heads), dim=0)
    return tuple(part.transpose(0, 1).unsqueeze(0) for part in (q, k, v))


def _rearrange_decode_qkv(
    mixed_qkv: torch.Tensor,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    allow_strided: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split decode QKV, preserving views for the native fused recurrent API.

    Packed rows may have padding and a storage offset. The native API accepts
    those views when each head is contiguous and the DMA row gap fits uint32.
    Other backends and unsupported layouts retain the contiguous contract.
    """
    num_tokens = mixed_qkv.shape[0]
    query, key, value = mixed_qkv.split((key_dim, key_dim, value_dim), dim=-1)
    if (
        allow_strided
        and num_tokens > 0
        and mixed_qkv.dtype == torch.bfloat16
        and head_k_dim == head_v_dim == 128
        and key_dim > 0
        and key_dim % head_k_dim == 0
        and value_dim % key_dim == 0
        and 1 <= value_dim // key_dim <= 16
        and mixed_qkv.stride(-1) == 1
        and mixed_qkv.stride(0) >= 2 * key_dim + value_dim
        and (mixed_qkv.stride(0) - head_k_dim) * mixed_qkv.element_size() <= _MAX_RECURRENT_GDN_DMA_GAP_BYTES
    ):
        return (
            query.view(1, num_tokens, key_dim // head_k_dim, head_k_dim),
            key.view(1, num_tokens, key_dim // head_k_dim, head_k_dim),
            value.view(1, num_tokens, value_dim // head_v_dim, head_v_dim),
        )
    return (
        query.contiguous().view(1, num_tokens, key_dim // head_k_dim, head_k_dim),
        key.contiguous().view(1, num_tokens, key_dim // head_k_dim, head_k_dim),
        value.contiguous().view(1, num_tokens, value_dim // head_v_dim, head_v_dim),
    )


_MAX_PACKED_GDN_STEPS = 4


def _run_packed_prefix(layer, metadata, qkv, a, b, gate, output) -> int:
    """Return the number of leading tokens whose output and state are final."""
    conv, state = layer.kv_cache[:2]
    updates = getattr(layer.kv_cache, "pending_update", None)
    verify = metadata.num_spec_decodes > 0
    steps = layer.num_spec + 1 if verify else 1
    # A mixed batch can consume the verification prefix without permuting KV slots.
    count = metadata.num_actual_tokens
    if metadata.num_prefills:
        count = metadata.gdn_spec_prefix if verify else 0
    if (
        count
        and metadata.num_decodes == (0 if verify else count)
        and steps <= _MAX_PACKED_GDN_STEPS
        and state.dtype == torch.float32
        and conv.dtype == torch.bfloat16
        and conv.shape[1:] == (steps + 2, qkv.size(1))
        and not getattr(layer, "use_gdn_recoverssm", False)
    ):
        if verify:
            history = metadata.spec_decode_metadata.spec_causal_conv1d
            indices = metadata.spec_state_indices_tensor
            lengths = history.query_start_loc
        else:
            history = metadata.non_spec_decode_metadata.causal_conv1d
            indices = _flatten_recurrent_state_indices(metadata.non_spec_state_indices_tensor, count)
            lengths = metadata.non_spec_decode_metadata.actual_seq_lengths
        torch.ops._C_ascend.gdn_decode(
            qkv[:count],
            a[:count],
            b[:count],
            layer.A_log,
            layer._recurrent_dt_bias_fp32,
            state,
            indices,
            lengths,
            conv,
            _get_packed_conv_weights(layer),
            _normalize_causal_cache_indices(history.cache_indices),
            gate[:count],
            layer.norm.weight,
            layer.norm.eps,
            output[:count],
            updates,
            metadata.gdn_seq_lens if updates is not None else None,
            layer.kv_cache.update_block_size if updates is not None else 0,
            history.num_accepted_tokens if verify else None,
            layer.norm.activation == "silu",
        )
        return count

    if updates is not None and metadata.num_actual_tokens:
        requests = metadata.num_decodes + metadata.num_prefills
        indices = _flatten_recurrent_state_indices(metadata.non_spec_state_indices_tensor, requests)
        torch.ops._C_ascend.gdn_materialize(
            state, updates, indices, metadata.gdn_seq_lens, metadata.num_decodes, layer.kv_cache.update_block_size
        )
    return 0


def _prefill_convolution(layer, metadata, qkv, weights, heads, exchange_state, split_decode):
    """Retain the previous PCP rank's history until the local convolution has read it."""
    conv = metadata.non_spec_prefill_metadata.causal_conv1d
    starts, slots, initial = conv.query_start_loc, conv.cache_indices, conv.initial_state_mode
    state = layer.kv_cache[0]
    decode = None
    if exchange_state:
        offsets = metadata.non_spec_query_start_loc
        first = max(0, offsets.shape[0] - 1 - metadata.num_prefills)
        prefill_slots = metadata.non_spec_state_indices_tensor[first:]
        width = layer.conv_kernel_size - 1
        tail = extract_last_width(qkv.transpose(0, 1), offsets[first:], width)
        group = get_pcp_group()
        history = group.all_gather(tail.unsqueeze(0).contiguous(), 0)
        if group.rank_in_group and prefill_slots.numel():
            state[prefill_slots, :width, :] = history[group.rank_in_group - 1].transpose(-1, -2)
    elif split_decode:
        rows, tokens = metadata.num_decodes, metadata.num_decode_tokens
        decode = _decode_convolution(layer, metadata, qkv[:tokens], weights)
        qkv = qkv[tokens:]
        # The recurrence can omit empty rows still present in the convolution.
        prefix = metadata.prefill_query_start_loc
        starts = prefix if prefix.numel() == starts.numel() - rows else starts[rows:] - tokens
        slots = slots[rows:]
        if initial is not None:
            initial = initial[rows:]

    result = causal_conv1d_fn(
        qkv,
        weights,
        layer.conv1d.bias,
        conv_states=state,
        query_start_loc=starts,
        cache_indices=_normalize_causal_cache_indices(slots),
        has_initial_state=initial,
        activation="silu" if layer.activation else None,
        pad_slot_id=PAD_SLOT_ID,
        null_block_id=0,
        head_num=heads,
    )
    if exchange_state and prefill_slots.numel():
        state[prefill_slots, :width, :] = history[-1].transpose(-1, -2)
    return result, decode


def _decode_convolution(layer, metadata, qkv, weights):
    conv = metadata.non_spec_decode_metadata.causal_conv1d
    slots, starts = conv.cache_indices, conv.query_start_loc
    if metadata.num_prefills:
        slots, starts = slots[: metadata.num_decodes], starts[: metadata.num_decodes + 1]
    return causal_conv1d_update(
        qkv,
        layer.kv_cache[0],
        weights,
        bias=layer.conv1d.bias,
        activation="silu" if layer.activation else None,
        conv_state_indices=_normalize_causal_cache_indices(slots),
        query_start_loc=starts,
        max_query_len=1,
        null_block_id=0,
        out=torch.empty_like(qkv),
    )


def _recurrent_options(layer, qkv: torch.Tensor) -> dict:
    dt_bias = getattr(layer, "_recurrent_dt_bias_fp32", layer.dt_bias)
    if (
        qkv.dtype == torch.bfloat16
        and layer.head_k_dim == layer.head_v_dim == 128
        and layer.A_log.dtype == torch.float32
        and dt_bias is not None
        and dt_bias.dtype == torch.float32
        and _supports_fused_recurrent_gdn()
    ):
        return dict(
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            A_log=layer.A_log,
            dt_bias=dt_bias,
        )
    return {}


def _decode_qkv(layer, packed, fusion):
    return _rearrange_decode_qkv(
        packed,
        layer.key_dim // layer.tp_size,
        layer.value_dim // layer.tp_size,
        layer.head_k_dim,
        layer.head_v_dim,
        allow_strided=bool(fusion),
    )


def _recurrent_gdn(layer, metadata, qkv, gates, fusion, *, verify=False):
    q, k, v = qkv
    g, beta = gates
    if not fusion:
        q, k = l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous())
    if verify:
        decode = metadata.spec_decode_metadata
        slots = metadata.spec_state_indices_tensor
        history = decode.spec_causal_conv1d
        # Adaptive batches may accept more tokens than this query contains.
        # Keep the upstream state-table ABI for those batches.
        if decode.use_upstream_recurrent:
            output, _ = fused_recurrent_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                scale=k.shape[-1] ** -0.5,
                initial_state=layer.kv_cache[1],
                inplace_final_state=True,
                cu_seqlens=history.query_start_loc,
                ssm_state_indices=slots,
                num_accepted_tokens=history.num_accepted_tokens,
            )
            return output
        indices = _flatten_recurrent_state_indices(slots, q.shape[1], history.query_start_loc)
        fusion = dict(fusion, num_accepted_tokens=history.num_accepted_tokens.to(torch.int32))
    else:
        decode = metadata.non_spec_decode_metadata
        indices = _flatten_recurrent_state_indices(metadata.non_spec_state_indices_tensor, metadata.num_decode_tokens)
    return recurrent_gated_delta_rule(
        q.squeeze(0),
        k.squeeze(0),
        v.squeeze(0),
        layer.kv_cache[1],
        g=g.squeeze(0),
        beta=beta.squeeze(0),
        scale=k.shape[-1] ** -0.5,
        actual_seq_lengths=decode.actual_seq_lengths,
        ssm_state_indices=indices,
        **fusion,
    ).unsqueeze(0)


def _verify_gdn(layer, metadata, qkv, gates, weights, fusion, recover):
    spec = metadata.spec_decode_metadata
    history = spec.spec_causal_conv1d
    update = causal_conv1d_update_varlen if spec.use_upstream_conv else causal_conv1d_update
    convolved = update(
        qkv,
        layer.kv_cache[0],
        weights,
        bias=layer.conv1d.bias,
        activation="silu" if layer.activation else None,
        conv_state_indices=_normalize_causal_cache_indices(history.cache_indices),
        num_accepted_tokens=history.num_accepted_tokens,
        query_start_loc=history.query_start_loc,
        max_query_len=layer.num_spec + 1,
        null_block_id=0,
        out=torch.empty_like(qkv),
    )
    projected = _decode_qkv(layer, convolved, fusion)
    if recover:
        a, b = gates
        return gdn_recoverssm_verify(
            layer.A_log,
            a.squeeze(0),
            b.squeeze(0),
            layer.dt_bias,
            *projected,
            checkpoint_state=layer.kv_cache[1],
            replay_cache=layer.kv_cache[2],
            query_start_loc=history.query_start_loc,
            state_indices=metadata.spec_state_indices_tensor[:, 0],
            spec_query_len=layer.num_spec + 1,
        )
    return _recurrent_gdn(layer, metadata, projected, gates, fusion, verify=True)


def _finish_gdn(layer, output, gate):
    if gate is not None:
        output.copy_(layer.norm(output.flatten(0, 1), gate.flatten(0, 1)).view_as(output))
    maybe_save_kv_layer_to_connector(layer.prefix, [])


def _prefill_gdn(layer, attn_metadata, qkv, gates, raw_beta, raw_prefill_qkv, *, exchange, fusion, fused_output):
    """Run the prefill backend. A fused state store also writes the gated output."""
    q, k, v = qkv
    g, beta = gates
    starts = attn_metadata.prefill_query_start_loc
    slots = attn_metadata.prefill_state_indices
    initial_mask = attn_metadata.prefill_has_initial_state
    ssm_state = layer.kv_cache[1]
    # Both fused prefill kernels (torch_npu.npu_chunk_gated_delta_rule and
    # fla_npu's chunk_gated_delta_rule_fwd) only support bfloat16 inputs.
    # Gate on the model dtype so fp16 models (e.g. ColQwen3.5) fall back
    # to the Triton pipeline instead of hitting an aclnn dtype error.
    use_checkpoint_prefill = getattr(layer, "_ascend_internal_checkpoint_enabled", False) and layer._exports_checkpoints
    supports_fused_prefill = q.dtype == torch.bfloat16 and not use_checkpoint_prefill and not exchange
    use_fla_gdn_prefill = supports_fused_prefill and get_current_hardware_profile().supports(
        HardwareCapability.FLA_GDN_PREFILL
    )
    fla_gdn_prefill_op = _get_fla_gdn_prefill_op() if use_fla_gdn_prefill else None
    # The built-in fused operator is NPU-only. Keep CPU/unit-test
    # dispatch on the Triton-compatible path even when its availability
    # probe was cached globally.
    use_fused_chunk = (
        fla_gdn_prefill_op is None
        and supports_fused_prefill
        and q.device.type != "cpu"
        and AscendGatedDeltaNetAttention._probe_fused_chunk()
    )
    chunk_io = (
        fused_output is not None
        and layer.norm.activation == "sigmoid"
        and fusion
        and fla_gdn_prefill_op is not None
        and ssm_state.dtype == torch.float32
        and slots.dtype == torch.int32
        and 0 < q.size(1) + slots.numel() * 32 <= 65535
        and not get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL_CHUNK32)
    )
    if chunk_io:
        g, beta, initial_state = torch.ops._C_ascend.gdn_chunk_prepare(
            g.squeeze(0), beta.squeeze(0), layer.A_log, fusion["dt_bias"], ssm_state, slots, initial_mask
        )
    elif fusion:
        g, beta = DeviceOperator.fused_gdn_gating(
            layer.A_log,
            g.squeeze(0).contiguous(),
            beta.squeeze(0).contiguous(),
            layer.dt_bias,
        )

    if use_checkpoint_prefill:
        initial_state = gather_ssm_states(ssm_state, slots, initial_mask)
        result, last_state = run_gdn_checkpoint_prefill(
            layer,
            attn_metadata,
            raw_prefill_qkv,
            q,
            k,
            v,
            g,
            beta,
            initial_state,
        )
        scatter_ssm_states_(ssm_state, slots, last_state.to(ssm_state.dtype))
    elif fla_gdn_prefill_op is not None:
        if not chunk_io:
            initial_state = gather_ssm_states(ssm_state, slots, initial_mask)
        # The A5 operator applies sigmoid internally and consumes the unprocessed b.
        beta_fla = beta
        if get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL_CHUNK32):
            beta_fla = raw_beta.unsqueeze(0)
        (result, last_state) = DeviceOperator.fla_gdn_prefill(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta_fla,
            initial_state=initial_state,
            scale=k.shape[-1] ** -0.5,
            prebuilt_meta=attn_metadata.non_spec_prefill_metadata.chunk,
            fused_fwd=fla_gdn_prefill_op,
        )
        if chunk_io:
            core_attn_out, output_gate = fused_output
            torch.ops._C_ascend.gdn_chunk_finish(
                ssm_state,
                slots,
                last_state,
                result.squeeze(0),
                output_gate,
                layer.norm.weight,
                layer.norm.eps,
                core_attn_out,
            )
            return None
        scatter_ssm_states_(
            ssm_state,
            slots,
            last_state.to(ssm_state.dtype).contiguous(),
        )
    elif use_fused_chunk:
        # Gather only the selected rows. Generic advanced indexing first
        # materializes the complete cache when ssm_state has a padded
        # batch stride under the hybrid KV-cache manager.
        initial_state = gather_ssm_states(
            ssm_state,
            slots,
            initial_mask,
            output_dtype=torch.bfloat16,
        )
        result, last_state = AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            cu_seqlens=starts,
            scale=k.shape[-1] ** -0.5,
        )
        scatter_ssm_states_(
            ssm_state,
            slots,
            last_state,
        )
    else:
        # Under the hybrid KV-cache manager the state cache is a view
        # over padded physical pages, so ``ssm_state[indices]`` would
        # first copy the entire cache on NPU. Gather only the selected
        # rows there; a packed contiguous cache keeps the plain index.
        padded_state = ssm_state.stride(0) != ssm_state[0].numel()
        if padded_state:
            initial_state = gather_ssm_states(
                ssm_state,
                slots,
                initial_mask,
            )
        else:
            initial_state = ssm_state[slots]
            clear_ssm_states(initial_state, initial_mask)
        (result, last_state) = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state.transpose(-1, -2).contiguous(),
            output_final_state=True,
            cu_seqlens=starts,
            prebuilt_meta=attn_metadata.non_spec_prefill_metadata.chunk,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
        )
        final_state = last_state.transpose(-1, -2).contiguous().to(ssm_state.dtype)
        if padded_state:
            scatter_ssm_states_(ssm_state, slots, final_state)
        else:
            ssm_state[slots] = final_state
    return result


class AscendGatedDeltaNetAttention(GatedDeltaNetAttention):
    @torch.no_grad()
    def _pack_conv_weights(self) -> None:
        """Refresh the kernel-layout convolution parameter in place."""
        _pack_conv_weights(_get_base_conv1d(self))
        _refresh_recurrent_gate_bias(self)

    # Cached fused-op availability probe result, shared across all layers so the
    # smoke call runs at most once per process.
    _fused_chunk_available: bool | None = None

    @classmethod
    def _probe_fused_chunk(cls) -> bool:
        """Whether ``torch_npu.npu_chunk_gated_delta_rule`` can actually be used.

        The interface must exist AND a minimal smoke call must succeed (the op is
        unavailable on some CANN builds / devices). Any failure disables the
        fused path so we fall back to the Triton pipeline. The result is cached
        on the class, so only the first layer runs the smoke call.
        """
        if cls._fused_chunk_available is not None:
            return cls._fused_chunk_available

        if not hasattr(torch_npu, "npu_chunk_gated_delta_rule"):
            cls._fused_chunk_available = False
            return False

        # TODO(2026/8/6): The A5‑specific implementation is not available in the official release.
        # Invoking npu_chunk_gated_delta_rule will result in errors.
        # Remove this conditional block after the new A5 CANN package is released.
        try:
            # Minimal smoke call matching the op constraints (Dk == Dv == 128,
            # Nv % Nk == 0). B=1, one short sequence.
            device = torch.npu.current_device()
            dk = dv = 128
            nk, nv, seqlen = 1, 1, 64
            q = torch.zeros((seqlen, nk, dk), dtype=torch.bfloat16, device=device)
            k = torch.zeros((seqlen, nk, dk), dtype=torch.bfloat16, device=device)
            v = torch.zeros((seqlen, nv, dv), dtype=torch.bfloat16, device=device)
            beta = torch.full((seqlen, nv), 0.5, dtype=torch.bfloat16, device=device)
            g = torch.full((seqlen, nv), -0.1, dtype=torch.float32, device=device)
            initial_state = torch.zeros((1, nv, dv, dk), dtype=torch.bfloat16, device=device)
            actual_seq_lengths = torch.tensor([seqlen], dtype=torch.int32, device=device)
            torch_npu.npu_chunk_gated_delta_rule(
                q,
                k,
                v,
                beta=beta,
                initial_state=initial_state,
                actual_seq_lengths=actual_seq_lengths,
                scale=dk**-0.5,
                g=g,
            )
            torch.npu.synchronize()
            cls._fused_chunk_available = True
        except Exception:
            cls._fused_chunk_available = False
        return cls._fused_chunk_available

    @classmethod
    def _supports_host_metadata_prefill(cls) -> bool:
        """Whether an available fused prefill path only needs host metadata."""
        use_fla_gdn_prefill = get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL)
        if use_fla_gdn_prefill and _get_fla_gdn_prefill_op() is not None:
            return True
        return cls._probe_fused_chunk()

    @staticmethod
    def _chunk_gated_delta_rule_fused(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused prefill path using ``torch_npu.npu_chunk_gated_delta_rule``.

        Drop-in replacement for the Triton ``chunk_gated_delta_rule`` pipeline
        (chunk_scaled_dot_kkt_fwd + solve_tril + recompute_w_u_fwd + ...).
        The fused CANN operator expects TND layout and does NOT apply q/k L2 norm
        or the chunk-local cumsum of ``g`` internally, so q/k are normalized here
        and the raw ``g`` is passed through.

        Args:
            q, k: ``[1, T, Nk, Dk]``   v: ``[1, T, Nv, Dv]``
            g, beta: ``[1, T, Nv]``    g is fp32 (<=0), beta is (0, 1).
            initial_state: ``[N, Nv, Dv, Dk]`` — same layout as ``ssm_state``,
                no transpose required.
            cu_seqlens: cumulative prefill query start locations ``[N+1]``.
            scale: query scaling factor (``Dk ** -0.5``).

        Returns:
            o: ``[1, T, Nv, Dv]`` and final_state: ``[N, Nv, Dv, Dk]``.
        """
        # TND layout: drop the leading batch dim (batch size is always 1 here).
        q = l2norm_fwd(q.contiguous()).squeeze(0).contiguous()  # [T, Nk, Dk]
        k = l2norm_fwd(k.contiguous()).squeeze(0).contiguous()  # [T, Nk, Dk]
        v = v.squeeze(0).contiguous()  # [T, Nv, Dv]
        g = g.squeeze(0).to(torch.float32).contiguous()  # [T, Nv]
        beta = beta.squeeze(0).to(v.dtype).contiguous()  # [T, Nv]

        # The fused op only supports a bfloat16 initial_state, while ssm_state may
        # be float32 (the recurrent path keeps fp32 state). Cast to bf16 here.
        initial_state = initial_state.to(torch.bfloat16).contiguous()

        # actual_seq_lengths is per-batch sequence length [N] (per the interface
        # doc), derived from the cumulative query_start_loc.
        actual_seq_lengths = torch.diff(cu_seqlens).to(torch.int32)

        o, final_state = torch_npu.npu_chunk_gated_delta_rule(
            q,
            k,
            v,
            beta=beta,
            initial_state=initial_state,
            actual_seq_lengths=actual_seq_lengths,
            scale=scale,
            g=g,
        )
        return o.unsqueeze(0), final_state

    def _split_ba_for_tp(self, ba: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self, "split_ba"):
            return self.split_ba(ba)
        return ba.chunk(2, dim=-1)

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], ...]:
        shapes = MambaStateShapeCalculator.gated_delta_net_state_shape(
            self.tp_size,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.conv_kernel_size,
            self.num_spec,
        )
        if getattr(self, "use_gdn_recoverssm", False):
            return (
                *shapes,
                (self.num_v_heads // self.tp_size, self.num_spec + 1, self.head_v_dim + self.head_k_dim + 1),
            )
        return shapes

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        dtypes = GatedDeltaNetAttention.get_state_dtype(self)
        return (*dtypes, torch.float32) if getattr(self, "use_gdn_recoverssm", False) else dtypes

    def _warmup_prefill_kernels(self, qkv_or_qkvz: torch.Tensor, v_dim: int) -> None:
        return

    def _warmup_prefill_kernels_v0202(self, mixed_qkv: torch.Tensor) -> None:
        return

    def get_attn_backend(self) -> type[AttentionBackend]:
        if getattr(self, "use_gdn_recoverssm", False):
            return AscendGDNRecoverSSMAttentionBackend
        if hasattr(getattr(self, "out_proj", None), "pcp_group"):
            return AscendGDNPCPBackend
        return AscendGDNFusedAttentionBackend

    def forward(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor = None,
    ):
        """
        Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op)
        3. Output projection
        """
        pcp_group = getattr(self.out_proj, "pcp_group", None)
        if pcp_group is not None:
            hidden_states = torch.ops.vllm.pcp_gather_tokens(hidden_states, pcp_group.world_size, self.prefix)
        if pcp_group is None and hidden_states.dtype == torch.bfloat16 and _supports_packed_gdn(self):
            if self.in_proj_qkvz.weight.dtype == torch.bfloat16:
                mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
                ba, _ = self.in_proj_ba(hidden_states)
                core_attn_out = hidden_states.new_zeros((hidden_states.size(0), self.num_v_heads, self.head_v_dim))
            else:
                quantized, scale, ba, core_attn_out = torch.ops._C_ascend.gdn_project_quantize(
                    hidden_states, self.in_proj_ba.weight
                )
                mixed_qkvz, _ = self.in_proj_qkvz(PreparedLinearInput(quantized, scale, hidden_states.dtype))
            torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(mixed_qkvz, ba, core_attn_out, self.prefix)
        else:
            mixed_qkv, z, b, a = _project_gdn_inputs(self, hidden_states)
            # Empty and masked rows must start at zero for every backend.
            core_attn_out = torch.zeros_like(z, memory_format=torch.contiguous_format)
            torch.ops.vllm.qwen_gdn_attention_core(mixed_qkv, b, a, core_attn_out, self.prefix, False)
            core_attn_out = self.norm(core_attn_out.flatten(0, 1), z.flatten(0, 1)).reshape_as(z)

        out, _ = self.out_proj(core_attn_out.flatten(1))
        if pcp_group is not None:
            out = torch.ops.vllm.pcp_scatter_tokens(out, pcp_group.world_size, self.prefix)
        if output is not None:
            output[: out.shape[0]] = out
        return out

    def _forward_core_fused_norm(self, mixed_qkv, b, a, output_gate, core_attn_out):
        self._forward_core(mixed_qkv, b, a, core_attn_out, output_gate=output_gate)

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        output_gate: torch.Tensor | None = None,
    ) -> None:
        """Run the recurrent prefix and remaining tokens in one KV transfer window."""
        forward_context = get_forward_context()
        attn_metadata: AttentionMetadata = forward_context.attn_metadata

        if getattr(self, "_ascend_internal_checkpoint_enabled", False):
            ensure_gdn_checkpoint_workspace(self, mixed_qkv)

        if attn_metadata is None:
            # V1 profile run
            return
        head_sharded_pcp = hasattr(getattr(self, "out_proj", None), "pcp_group")
        if head_sharded_pcp and self.prefix not in attn_metadata:
            # MRV2 profiling may omit the recurrent layers from the metadata.
            return

        # Layerwise KV pool hooks must stay inside the custom op body: the
        # forward() caller region is traced by Dynamo in fullgraph mode, and
        # these side effects (thread locks, connector waits) would break the
        # graph. Waiting here still orders the deferred mamba state copy and
        # the layer load before conv/attention kernels touch mamba state.
        wait_for_kv_layer_from_connector(self.prefix)
        record_attention_compute_start()
        assert isinstance(attn_metadata, dict)
        attn_metadata = attn_metadata[self.prefix]
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        verified_tokens = 0
        if output_gate is not None:
            verified_tokens = _run_packed_prefix(self, attn_metadata, mixed_qkv, a, b, output_gate, core_attn_out)
            if verified_tokens == attn_metadata.num_actual_tokens:
                maybe_save_kv_layer_to_connector(self.prefix, [])
                return
            suffix = slice(verified_tokens, attn_metadata.num_actual_tokens)
            mixed_qkv = mixed_qkv[suffix]
            a, b = a[suffix].contiguous(), b[suffix].contiguous()
            output_gate, core_attn_out = output_gate[suffix], core_attn_out[suffix]

        has_spec_decode = attn_metadata.num_spec_decodes > 0 and not verified_tokens
        mixed = has_spec_decode and (attn_metadata.num_prefills or attn_metadata.num_decodes)
        live = attn_metadata.num_actual_tokens - verified_tokens
        if output_gate is None:
            mixed_qkv, a, b = mixed_qkv[:live], a[:live], b[:live]

        # Native recurrence consumes raw gates and strided Q/K/V. RecoverSSM
        # and adaptive verification have their own preprocessing contracts.
        recover = has_spec_decode and getattr(self, "use_gdn_recoverssm", False)
        adaptive = has_spec_decode and attn_metadata.spec_decode_metadata.use_upstream_recurrent
        fusion = _recurrent_options(self, mixed_qkv) if not (recover or adaptive) else {}
        weights = _get_packed_conv_weights(self)
        if fusion or recover:
            g, beta = a.unsqueeze(0), b.unsqueeze(0)
        else:
            g, beta = DeviceOperator.fused_gdn_gating(self.A_log, a, b, self.dt_bias)

        spec_output = None
        if has_spec_decode:
            if mixed:
                spec = attn_metadata.spec_token_indx
                other = attn_metadata.non_spec_token_indx
                verify_qkv, mixed_qkv = mixed_qkv.index_select(0, spec), mixed_qkv.index_select(0, other)
                verify_gates = g.index_select(1, spec), beta.index_select(1, spec)
                a, b = a.index_select(0, other), b.index_select(0, other)
                if recover:
                    g, beta = DeviceOperator.fused_gdn_gating(self.A_log, a, b, self.dt_bias)
                elif fusion:
                    g, beta = a.unsqueeze(0), b.unsqueeze(0)
                else:
                    g, beta = g.index_select(1, other), beta.index_select(1, other)
            else:
                verify_qkv, verify_gates = mixed_qkv, (g, beta)
            spec_output = _verify_gdn(self, attn_metadata, verify_qkv, verify_gates, weights, fusion, recover)
            if not mixed:
                core_attn_out[:live].copy_(spec_output.squeeze(0))
                _finish_gdn(self, core_attn_out[:live], output_gate)
                return

        rows = attn_metadata.num_decode_tokens
        decode = None
        if attn_metadata.num_prefills:
            # The checkpoint exporter needs the unmodified convolution input.
            raw = mixed_qkv[rows:] if attn_metadata.checkpoint is not None else None
            exchange = get_pcp_group().world_size > 1 and not head_sharded_pcp
            split = not has_spec_decode and attn_metadata.num_decodes > 0
            heads = 0
            if self.head_k_dim == self.head_v_dim and self.head_k_dim % 16 == 0:
                heads = (2 * self.num_k_heads + self.num_v_heads) // self.tp_size
            convolved, prefix = _prefill_convolution(
                self, attn_metadata, mixed_qkv, weights, heads, exchange, split and not exchange
            )
            if heads:
                qkv = _split_head_first_conv_output(
                    convolved, self.num_k_heads // self.tp_size, self.num_v_heads // self.tp_size
                )
            else:
                qkv = self.rearrange_mixed_qkv(convolved)
            if split:
                if prefix is None:
                    decode_qkv = tuple(x[:, :rows] for x in qkv)
                    qkv = tuple(x[:, rows:] for x in qkv)
                else:
                    decode_qkv = _decode_qkv(self, prefix, fusion)
                decode = _recurrent_gdn(self, attn_metadata, decode_qkv, (g[:, :rows], beta[:, :rows]), fusion)
                g, beta, b = g[:, rows:], beta[:, rows:], b[rows:]
            result = _prefill_gdn(
                self,
                attn_metadata,
                qkv,
                (g, beta),
                b,
                raw,
                exchange=exchange,
                fusion=fusion,
                fused_output=(core_attn_out, output_gate) if not (split or mixed) and output_gate is not None else None,
            )
            if result is None:
                maybe_save_kv_layer_to_connector(self.prefix, [])
                return
            if split:
                result = torch.cat((decode, result), dim=1)
        else:
            convolved = _decode_convolution(self, attn_metadata, mixed_qkv, weights)
            result = _recurrent_gdn(self, attn_metadata, _decode_qkv(self, convolved, fusion), (g, beta), fusion)

        if mixed:
            # Keep request order even when verification and prefill are interleaved.
            core_attn_out[:live].index_copy_(0, attn_metadata.spec_token_indx, spec_output.squeeze(0))
            core_attn_out[:live].index_copy_(0, attn_metadata.non_spec_token_indx, result.squeeze(0))
        else:
            core_attn_out[:live].copy_(result.squeeze(0))
        _finish_gdn(self, core_attn_out[:live], output_gate)
