# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend QSA owner for Qwen3.8-Flash-Next."""

from collections.abc import Iterable
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, cast

import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.models.utils import AutoWeightsLoader

# Upstream model and QSA import each other; initialize the model first when
# this submodule is imported directly, independently of lazy package exports.
from vllm.models.qwen4_exp.amd import model as _upstream_model  # noqa: F401
from vllm.models.qwen4_exp.amd import qsa as upstream_qsa
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    canonicalize_singleton_dim_strides,
    get_dtype_size,
)
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport, AttentionImplBase, CommonAttentionMetadata
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.context_parallel.sfa_dcp_utils import get_sfa_pcp_global_metadata
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import attention_transfer_window
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.ops.triton.linearnorm import qsa_rmsnorm_mrope as _qsa_rmsnorm_mrope  # noqa: F401
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    can_fuse_qsa_compress_norm_store,
    gather_rotary_rows,
    qsa_compress_groups_with_ratio,
    qsa_store_cache_rows,
)

from .attention_dispatch import build_qsa_request_plan, dispatch_qsa_attention
from .gbsa import GBSA_PAGE_SIZE, qsa_gbsa_attention
from .lightning_indexer import QSAIndexerMetadataProtocol, qsa_select_paged_tokens_lightning_v2
from .topk_buffer import share_topk_buffer

if TYPE_CHECKING:
    import vllm.models.qwen4_exp.amd.qsa_indexer as upstream_indexer
    import vllm.models.qwen4_exp.common.qsa_indexer as qsa_indexer
    from vllm.models.qwen4_exp.common.qsa_indexer import (
        QSAIndexerBackend,
        QSAIndexerMetadataBuilder,
        QSARawKeyCache,
    )

    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

    class _PCPQSAIndexerMetadata(QSAIndexerMetadataProtocol, Protocol):
        write_metadata: QSAIndexerMetadataProtocol

else:
    import vllm.models.qwen4_exp.amd.qsa_indexer as upstream_indexer  # type: ignore[import-not-found]
    import vllm.models.qwen4_exp.common.qsa_indexer as qsa_indexer  # type: ignore[import-not-found]

    QSAIndexerBackend = qsa_indexer.QSAIndexerBackend
    QSAIndexerMetadataBuilder = qsa_indexer.QSAIndexerMetadataBuilder
    QSARawKeyCache = qsa_indexer.QSARawKeyCache

# The upstream backend class is renamed per tree; the class definition below
# carries the resulting valid-type/misc ignores.
UpstreamQSABackend = upstream_qsa.Qwen4ExpQSABackend  # type: ignore[attr-defined]

QSA_INDEXER_KERNEL_BLOCK_SIZE = 512
# QSA preparation processes sixteen heads per vector block. The decoder
# reduces four heads at a time with at most twenty 192-token splits.
_PREPARE_HEADS = 16
_MAX_VECTOR_BLOCKS = (1 << 16) - 1
_MAX_RANKED_TOKENS = 20 * 192
_MROPE_SECTIONS = (11, 11, 10)


def _supports_interleaved_mrope(rotary) -> bool:
    return (
        getattr(rotary, "rotary_dim", None) == 64
        and getattr(rotary, "is_neox_style", False)
        and getattr(rotary, "mrope_interleaved", False)
        and tuple(getattr(rotary, "mrope_section", None) or ()) == _MROPE_SECTIONS
    )


QSAKVCache: TypeAlias = tuple[torch.Tensor, torch.Tensor]


def _gather_pcp_cache_rows(
    rows: torch.Tensor, pcp_context: "AscendPCPAttentionContext", num_write_tokens: int
) -> torch.Tensor:
    if rows.shape[0] != pcp_context.local_num_tokens:
        raise ValueError("QSA PCP cache input must include the rank-local padding")
    gathered, _ = all_gather_async(rows.contiguous(), get_pcp_group(), async_op=False)
    return gathered.index_select(0, pcp_context.hidden_restore_idx[:num_write_tokens])


def _store_qsa_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store rows with the fused kernel without compacting a strided cache."""
    if cache.shape[2] > 1:
        # A QSA page keeps each token's KV heads adjacent in memory.
        cache = cache.view(cache.shape[0], cache.shape[1], 1, -1)
        rows = rows.flatten(1)
    flat_slots = slot_mapping.reshape(-1)
    qsa_store_cache_rows(cache, flat_slots, rows)


def _qsa_cache_is_bound(kv_cache: QSAKVCache) -> bool:
    return isinstance(kv_cache, tuple) and all(cache.numel() for cache in kv_cache)


def apply_qsa_rope(
    rotary_emb: torch.nn.Module,
    positions: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE using the QSA head width rather than the main Q/K width."""
    rotary_dim = int(rotary_emb.rotary_dim)
    cache = rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
    sections = list(getattr(rotary_emb, "mrope_section", []))
    # Keep the materialized normalization/RoPE boundary portable on Ascend.
    # The CUDA/ROCm variants use a Triton MRoPE gather here; advanced indexing
    # has identical semantics and is graph-capturable by the NPU backend.
    use_merged_cache = False
    # Compression emits rows for every scheduled token, including rows whose
    # compressed slot is invalid.  Never let such dead-row metadata reach the
    # NPU Index kernel as an out-of-range address.  This materializes only the
    # tiny position index, not any KV-cache tensor.
    safe_positions = positions.clamp(0, cache.shape[0] - 1).contiguous()
    cos_sin = cache[safe_positions]
    cos, sin = cos_sin.chunk(2, dim=-1)

    if positions.ndim == 2 and not use_merged_cache:
        if getattr(rotary_emb, "mrope_interleaved", False):
            merged_cos = cos[0].clone()
            merged_sin = sin[0].clone()
            merged_cos[..., 1 : sections[1] * 3 : 3] = cos[1, ..., 1 : sections[1] * 3 : 3]
            merged_cos[..., 2 : sections[2] * 3 : 3] = cos[2, ..., 2 : sections[2] * 3 : 3]
            merged_sin[..., 1 : sections[1] * 3 : 3] = sin[1, ..., 1 : sections[1] * 3 : 3]
            merged_sin[..., 2 : sections[2] * 3 : 3] = sin[2, ..., 2 : sections[2] * 3 : 3]
            cos, sin = merged_cos, merged_sin
        else:
            cos = torch.cat(
                [part[i] for i, part in enumerate(cos.split(sections, dim=-1))],
                dim=-1,
            )
            sin = torch.cat(
                [part[i] for i, part in enumerate(sin.split(sections, dim=-1))],
                dim=-1,
            )

    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rotary = tensor[..., :rotary_dim]
    if getattr(rotary_emb, "is_neox_style", False):
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat(
            (first * cos - second * sin, second * cos + first * sin),
            dim=-1,
        )
    else:
        even = rotary[..., ::2]
        odd = rotary[..., 1::2]
        rotated = torch.stack(
            (even * cos - odd * sin, odd * cos + even * sin),
            dim=-1,
        ).flatten(-2)
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


class AscendQSAIndexer(upstream_indexer.QSAIndexer):
    """QSA indexer using NPU-compatible cache, RoPE and top-k operators."""

    if TYPE_CHECKING:
        raw_key_cache: QSARawKeyCache
        compressed_key_cache: qsa_indexer.QSACompressedKeyCache

    def configure_pcp_cache_backends(self, vllm_config: VllmConfig) -> None:
        # Only the cache owners need new backends. Keep upstream's indexer
        # projection, cache dtype and ring configuration.
        raw = self.raw_key_cache
        compressed = self.compressed_key_cache
        static_context = vllm_config.compilation_config.static_forward_context
        del static_context[raw.prefix], static_context[compressed.prefix]
        self.raw_key_cache = AscendPCPQSARawKeyCache(
            vllm_config=vllm_config,
            head_size=raw.key_head_size,
            dtype=raw.dtype,
            cache_rope_positions=raw.cache_rope_positions,
            cache_config=raw.cache_config,
            prefix=raw.prefix,
            compress_ratio=raw.compress_ratio,
        )
        self.compressed_key_cache = AscendPCPQSACompressedKeyCache(
            vllm_config=vllm_config,
            head_size=compressed.head_size,
            dtype=compressed.dtype,
            cache_config=compressed.cache_config,
            prefix=compressed.prefix,
            compress_ratio=compressed.compress_ratio,
        )

    def _metadata(
        self,
    ) -> tuple[QSAIndexerMetadataProtocol, QSAIndexerMetadataProtocol] | None:
        """Read paired QSA metadata without a graph-breaking host sync."""
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return None
        raw = cast(QSAIndexerMetadataProtocol, metadata[self.raw_key_cache.prefix])
        compressed = cast(
            QSAIndexerMetadataProtocol,
            metadata[self.compressed_key_cache.prefix],
        )
        if raw.num_actual_tokens != compressed.num_actual_tokens:
            raise RuntimeError("QSA side-cache metadata token counts disagree")
        # The common Ascend builder creates the paired logical positions
        # together. Avoid torch.equal here because checking an NPU tensor on
        # the host would synchronize the stream during FULL graph capture.
        return raw, compressed

    def _fused_norm_rope_eligible(
        self,
        tensor: torch.Tensor,
        positions: torch.Tensor,
        compressed_cache: torch.Tensor | None = None,
    ) -> bool:
        # Compression fusion uses the operator's tensor contract; the standalone
        # Norm/RoPE path also supports multiple heads and strided norm weights.
        if compressed_cache is not None:
            tensor_eligible = can_fuse_qsa_compress_norm_store(tensor, self.k_layernorm.weight, compressed_cache)
        else:
            tensor_eligible = (
                tensor.dtype == torch.bfloat16
                and tensor.ndim == 3
                and tensor.shape[-1] == 128
                and self.k_layernorm.weight.dtype == tensor.dtype
            )
        return bool(
            tensor_eligible
            and self.index_head_dim == 128
            and getattr(self.rotary_emb, "rotary_dim", None) == 64
            and getattr(self.rotary_emb, "is_neox_style", False)
            and (
                positions.ndim == 1
                or (
                    positions.ndim == 2
                    and positions.shape[0] == 3
                    and getattr(self.rotary_emb, "mrope_interleaved", False)
                    and tuple(getattr(self.rotary_emb, "mrope_section", None) or ()) == _MROPE_SECTIONS
                )
            )
        )

    def _fused_norm_rope(
        self,
        tensor: torch.Tensor,
        norm: torch.nn.Module,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        logger.info_once("QSA indexer is using fused RMSNorm + MRoPE.")
        cache = self.rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
        return torch.ops.vllm.triton_qsa_rmsnorm_mrope(
            tensor=tensor,
            weight=norm.weight,
            cos_sin=cache,
            positions=positions,
            eps=norm.variance_epsilon,
            mrope_section=list(self.rotary_emb.mrope_section) if positions.ndim == 2 else [],
            rope_dim=self.rotary_emb.rotary_dim,
        )

    def normalize_compressed_keys(
        self,
        pooled: torch.Tensor,
        first_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize and rotate compressed Indexer keys."""
        original_pooled = pooled
        original_positions = first_positions
        if getattr(self.rotary_emb, "mrope_section", None):
            first_positions = first_positions.transpose(0, 1)
        else:
            first_positions = first_positions[:, 0]
        pooled = pooled.reshape(-1, 1, self.index_head_dim)
        if not self._fused_norm_rope_eligible(pooled, first_positions):
            return super().normalize_compressed_keys(
                original_pooled,
                original_positions,
            )
        return self._fused_norm_rope(
            pooled,
            self.k_layernorm,
            first_positions,
        )

    def forward(  # type: ignore[misc, override]
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        attn: object,
        qkv: torch.Tensor | None = None,
        slot_mapping: torch.Tensor | None = None,
        gate_out: torch.Tensor | None = None,
        projected_qk: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run separate Ascend preparation with main's packed-input ABI."""
        del attn, qkv, slot_mapping, gate_out
        metadata = self._metadata()
        if metadata is None:
            # Preserve step-0 indices when later MTP steps reuse the buffer.
            if self.skip_topk and out is not None:
                return out, None
            if out is not None:
                # hidden_states is not sliced to num_tokens without
                # metadata, so fill the caller's real-token buffer instead
                # of copying a possibly larger tensor into it.
                out.fill_(-1)
                return out, None
            return torch.full(
                (hidden_states.shape[0], self.output_width),
                -1,
                dtype=torch.int32,
                device=hidden_states.device,
            ), None

        raw_metadata, compressed_metadata = metadata
        num_tokens = raw_metadata.num_actual_tokens
        pcp_active = getattr(raw_metadata, "pcp_context", None) is not None
        if not pcp_active:
            hidden_states = hidden_states[:num_tokens]
            positions = positions[..., :num_tokens]
        if projected_qk is None:
            query, token_k = self.project_qk(hidden_states, positions)
        else:
            query, token_k = self._prepare_index_projection(projected_qk[:num_tokens], positions)
        self._update_and_compress(
            token_k,
            positions,
            raw_metadata,
            compressed_metadata,
        )

        if self.skip_topk:
            if out is None:
                raise RuntimeError("QSA top-k reuse requires an output buffer")
            return out, None
        return self._select(query[:num_tokens] if pcp_active else query, compressed_metadata, out), None

    def project_qk(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.index_head_dim != 128:
            return super().project_qk(hidden_states, positions)
        qk, _ = self.index_qk_proj(hidden_states)
        return self._prepare_index_projection(qk, positions)

    def _prepare_index_projection(self, qk: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        query, key = qk.split(
            (self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim), dim=-1
        )
        query = query.reshape(-1, self.index_n_heads, self.index_head_dim)
        if self._fused_norm_rope_eligible(query, positions):
            query = self._fused_norm_rope(query, self.q_layernorm, positions)
        else:
            query = upstream_indexer.apply_qsa_rmsnorm(self.q_layernorm, query.flatten(0, 1)).reshape_as(query)
            query = apply_qsa_rope(self.rotary_emb, positions, query).to(self.indexer_dtype)
        return query, key.reshape(-1, 1, self.index_head_dim)

    def _update_and_compress(
        self,
        token_k: torch.Tensor,
        positions: torch.Tensor,
        raw_metadata: QSAIndexerMetadataProtocol,
        compressed_metadata: QSAIndexerMetadataProtocol,
        *,
        store_raw: bool = True,
    ) -> None:
        pcp_context = getattr(raw_metadata, "pcp_context", None)
        if pcp_context is not None:
            if TYPE_CHECKING:
                raw_metadata = cast(_PCPQSAIndexerMetadata, raw_metadata)
                compressed_metadata = cast(_PCPQSAIndexerMetadata, compressed_metadata)
            raw_metadata = raw_metadata.write_metadata
            compressed_metadata = compressed_metadata.write_metadata
            num_write_tokens = raw_metadata.num_actual_tokens
            token_k = _gather_pcp_cache_rows(token_k, pcp_context, num_write_tokens)
            if self.raw_key_cache.rope_position_cache is not None:
                gathered_positions = _gather_pcp_cache_rows(positions.movedim(-1, 0), pcp_context, num_write_tokens)
                positions = gathered_positions.movedim(0, -1)
        num_tokens = raw_metadata.num_actual_tokens
        raw_key_cache = self.raw_key_cache.key_cache
        rope_position_cache = self.raw_key_cache.rope_position_cache
        if rope_position_cache is None:
            position_rows = raw_metadata.logical_positions.view(-1, 1, 1).expand(-1, 1, 3)
        else:
            position_rows = qsa_indexer.canonical_qsa_rope_positions(positions)[:num_tokens].to(
                device=raw_key_cache.device
            )
        compressed_cache = self.compressed_key_cache.kv_cache
        if self._fused_norm_rope_eligible(token_k, positions, compressed_cache):
            rotary_cache = self.rotary_emb._match_cos_sin_cache_dtype(token_k)  # noqa: SLF001
            qsa_compress_groups_with_ratio(
                token_k[:num_tokens],
                position_rows,
                raw_key_cache,
                raw_metadata.block_table,
                raw_metadata.token_to_req,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_metadata.slot_mapping,
                self.compress_ratio,
                rope_position_cache,
                norm_weight=self.k_layernorm.weight,
                rotary_cache=rotary_cache,
                compressed_cache=compressed_cache,
                norm_eps=self.k_layernorm.variance_epsilon,
            )
        else:
            result = qsa_compress_groups_with_ratio(
                token_k[:num_tokens],
                position_rows,
                raw_key_cache,
                raw_metadata.block_table,
                raw_metadata.token_to_req,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_metadata.slot_mapping,
                self.compress_ratio,
                rope_position_cache,
            )
            assert result is not None
            pooled, first_positions = result
            normalized = self.normalize_compressed_keys(
                pooled,
                first_positions,
            )
            _store_qsa_cache_rows(
                self.compressed_key_cache.kv_cache,
                compressed_metadata.slot_mapping,
                normalized,
            )
        # Keep ring writes after the fused launch: other rows can still read
        # the previous ring contents while producing compressed groups.
        if not store_raw:
            return
        _store_qsa_cache_rows(raw_key_cache, raw_metadata.slot_mapping, token_k[:num_tokens])
        if rope_position_cache is not None:
            _store_qsa_cache_rows(
                rope_position_cache,
                raw_metadata.slot_mapping,
                position_rows,
            )

    def _select(
        self,
        query: torch.Tensor,
        metadata: QSAIndexerMetadataProtocol,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        logger.info_once(
            "QSA is using native request-batched LightningIndexerV2 through the CANN Torch interface (page_size=%d).",
            self.compressed_key_cache.kv_cache.shape[1],
        )
        return qsa_select_paged_tokens_lightning_v2(
            query,
            self.compressed_key_cache.kv_cache,
            metadata,
            self.token_topk,
            self.compress_ratio,
            out,
        )


class AscendQSAImpl(AttentionImplBase[Any]):
    """Minimal QSA attention implementation independent of FlashAttention."""

    supports_dcp = False
    supports_pcp = False

    def __init__(  # type: ignore[misc]
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        kv_cache_dtype: str,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = None
        self.alibi_slopes = None
        self.sinks = None
        self.sliding_window = (-1, -1)
        self.supports_quant_query_input = False

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: QSAKVCache,
        slot_mapping: torch.Tensor,
    ) -> None:
        del layer
        key_cache, value_cache = kv_cache
        _store_qsa_cache_rows(key_cache, slot_mapping, key)
        _store_qsa_cache_rows(value_cache, slot_mapping, value)

    def forward(  # type: ignore[misc]
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: QSAKVCache,
        attn_metadata: QSAIndexerMetadataProtocol,
        output: torch.Tensor,
        *,
        token_to_req: torch.Tensor,
        logical_positions: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # The base ABI forwards only `token_to_req`; the GBSA kernel also
        # needs the indexer-side positions/lengths, supplied by the Ascend
        # owner. Fail loudly rather than silently reading the wrong rows.
        if logical_positions is None or seq_lens is None:
            raise NotImplementedError(
                "Ascend QSA GBSA attention needs the indexer metadata; call it through AscendQwen4ExpQSAAttention."
            )
        return self._dispatch_qsa(
            layer,
            query,
            kv_cache,
            attn_metadata,
            output,
            token_to_req,
            logical_positions,
            seq_lens,
        )

    def _dispatch_qsa(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: QSAKVCache,
        attn_metadata: QSAIndexerMetadataProtocol,
        output: torch.Tensor,
        token_to_req: torch.Tensor,
        logical_positions: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Attend to a full causal prefix or the selected sparse groups."""
        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output
        causal = getattr(attn_metadata, "qsa_causal", None)
        if causal is not None:
            ends, lengths, table, mask = causal
            k, v = kv_cache
            pages, block, heads, dim = k.shape
            # Expose the intervening panel to FIA and skip it in the page
            # table. The two views keep their original K and V base offsets.
            width = heads * dim
            shape = (2 * pages - 1, block, width)
            stride = (block * width, width, 1)
            result, _ = torch_npu.npu_fused_infer_attention_score(
                query[:num_tokens],
                k.as_strided(shape, stride),
                v.as_strided(shape, stride),
                atten_mask=mask,
                block_table=table,
                block_size=block,
                input_layout="TND",
                actual_seq_lengths=ends,
                actual_seq_lengths_kv=lengths,
                num_key_value_heads=heads,
                num_heads=query.shape[1],
                scale=dim**-0.5,
                sparse_mode=3,
            )
            output[:num_tokens].copy_(result)
            return output
        selected_indices = layer.topk_indices_buffer[:num_tokens]
        key_cache, value_cache = kv_cache
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)
        packed_width = layer.indexer.token_topk // layer.indexer.compress_ratio + layer.indexer.compress_ratio - 1
        compact_indices = selected_indices[:, :packed_width]
        request_plan = getattr(attn_metadata, "qsa_request_plan", None)
        if request_plan is None:
            logger.info_once("QSA attention is using the CANN GBSA backend.")
            result = qsa_gbsa_attention(
                query[:num_tokens],
                key_cache,
                value_cache,
                compact_indices,
                attn_metadata.block_table,
                token_to_req[:num_tokens],
                logical_positions[:num_tokens],
                seq_lens,
                output[:num_tokens],
                prepared_metadata=getattr(
                    attn_metadata,
                    "qsa_gbsa_metadata",
                    None,
                ),
            )
            if getattr(attn_metadata, "pcp_full_graph", False):
                result.masked_fill_(logical_positions[:num_tokens, None, None] < 0, 0)
            return result
        return dispatch_qsa_attention(
            query[:num_tokens],
            key_cache,
            value_cache,
            compact_indices,
            attn_metadata.block_table,
            token_to_req[:num_tokens],
            logical_positions[:num_tokens],
            seq_lens,
            output[:num_tokens],
            request_plan,
        )

    @staticmethod
    def update_graph_params(
        update_stream,
        forward_context,
        num_tokens,
        vllm_config,
        speculative_config=None,
        draft_attn_metadatas=None,
    ):
        """QSA replay parameters live in persistent buffers; nothing to rebind."""


class AscendQSAMetadataBuilder(upstream_qsa.Qwen4ExpQSAMetadataBuilder):
    # FULL_DECODE_ONLY captures the standard GBSA path.
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def prepare_step_metadata(
        self,
        attn_metadata: dict[str, Any],
        layer_names: list[str],
        rows: int,
        prepared_metadata_ids: set[int],
    ) -> None:
        """Prepare shared QSA inputs after all cache metadata has been built."""
        from vllm_ascend.models.qwen4_exp.attention_dispatch import prepare_qsa_union_batches
        from vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_visible_lengths_triton import prepare_qsa_visible_lengths

        if not layer_names:
            return
        main_metadata = attn_metadata.get(layer_names[0])
        if main_metadata is None:
            return
        request_plan = getattr(main_metadata, "qsa_request_plan", None)
        if request_plan is None:
            return
        layer = self.vllm_config.compilation_config.static_forward_context.get(layer_names[0])
        if not hasattr(layer, "indexer"):
            return
        compressed_metadata = attn_metadata.get(layer.indexer.compressed_key_cache.prefix)
        if compressed_metadata is None:
            return
        if id(main_metadata) in prepared_metadata_ids:
            return
        device = compressed_metadata.seq_lens.device
        max_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
        signature = (device, max_tokens)
        buffer_cache = getattr(self, "_qsa_visible_length_buffers", None)
        if buffer_cache is None:
            buffer_cache = {}
            self._qsa_visible_length_buffers = buffer_cache
        visible_lengths = buffer_cache.get(signature)
        if visible_lengths is None:
            visible_lengths = torch.empty(max_tokens, dtype=torch.int32, device=device)
            buffer_cache[signature] = visible_lengths

        prepare_qsa_visible_lengths(
            compressed_metadata.logical_positions,
            compressed_metadata.seq_lens,
            compressed_metadata.token_to_req,
            visible_lengths,
            rows,
        )
        main_metadata.qsa_request_plan = prepare_qsa_union_batches(
            request_plan,
            visible_lengths,
            compressed_metadata.seq_lens,
            main_metadata.block_table,
        )
        prepared_metadata_ids.add(id(main_metadata))

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        *,
        for_capture: bool = False,
    ):
        pcp_context = getattr(common_attn_metadata, "pcp_context", None)
        full_pcp_graph = pcp_context is not None and common_attn_metadata.graph_pad_size >= 0
        if full_pcp_graph:
            common_attn_metadata = common_attn_metadata.replace(num_actual_tokens=common_attn_metadata.graph_pad_size)
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build or full_pcp_graph)
        metadata.pcp_full_graph = full_pcp_graph
        if pcp_context is not None and (full_pcp_graph or pcp_context.local_token_indices is not None):
            group = common_attn_metadata.pcp_cache_group_idx
            batch = pcp_context.global_batch
            num_write_tokens = batch.num_tokens_after_padding if full_pcp_graph else batch.num_tokens
            metadata.slot_mapping = pcp_context.global_slot_mappings[group, :num_write_tokens]
        metadata.qsa_request_plan = None
        if for_capture or full_pcp_graph:
            return metadata
        phases = common_attn_metadata.is_prefilling
        if phases is None or phases.device.type != "cpu":
            raise ValueError("QSA phase dispatch requires scheduler CPU is_prefilling metadata")
        if any(phases.tolist()):
            metadata.qsa_request_plan = build_qsa_request_plan(
                common_attn_metadata.query_start_loc_cpu,
                common_attn_metadata.num_actual_tokens,
                phases,
            )
        return metadata

    def build_for_cudagraph_capture(self, common_attn_metadata: CommonAttentionMetadata):
        # Capture dummy metadata need not carry live phase flags. Explicitly
        # bypass the prefill planner for the decode-only graph contract.
        return self.build(0, common_attn_metadata, fast_build=True, for_capture=True)


class AscendQSABackend(UpstreamQSABackend):  # type: ignore[valid-type, misc]
    # `get_builder_cls` returns the Ascend builder below rather than main's
    # ROCm builder, which only reserves Octave workspace for Octave cache
    # dtypes that Ascend's BF16/FP8 QSA cache never selects.
    # QSA pages are represented by descriptor-backed views. Consecutive
    # logical blocks may be separated by other cache owners in the common
    # vLLM pool, while each individual page remains dense.
    uses_descriptor_cache_view = True
    uses_qsa_page_major_kv_view = True
    static_graph_params = True

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_ASCEND"

    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [GBSA_PAGE_SIZE]

    @staticmethod
    def get_impl_cls() -> type[AscendQSAImpl]:
        return AscendQSAImpl

    @staticmethod
    def get_builder_cls() -> type[AscendQSAMetadataBuilder]:
        return AscendQSAMetadataBuilder

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Store main K/V in two page-major slots of one descriptor page."""
        if spec.head_size != spec.head_size_v:
            raise ValueError("QSA page-major K/V slots require symmetric head sizes")
        slot_bytes = spec.num_kv_heads * spec.head_size * get_dtype_size(spec.dtype)
        if spec.num_head_slots == 2 and spec.state_content_bytes == slot_bytes:
            return spec
        return replace(
            spec,
            num_head_slots=2,
            state_content_bytes=slot_bytes,
        )

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.BLNHC, KVCacheLayout.BLHNC)


class AscendQSACompressedKeyBackend(QSAIndexerBackend):
    selects_kernel_blocks_per_attention_group = True

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_COMPRESSED_KEY_ASCEND"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        # A 512-token kernel block contains 128 keys at 4:1 compression.
        return [QSA_INDEXER_KERNEL_BLOCK_SIZE]


class AscendQSACompressedKeyCache(qsa_indexer.QSACompressedKeyCache):
    def get_attn_backend(self) -> type[AttentionBackend]:
        block_size = self.cache_config.block_size
        if block_size and block_size % QSA_INDEXER_KERNEL_BLOCK_SIZE == 0:
            return AscendQSACompressedKeyBackend
        return super().get_attn_backend()


# The upstream owner resolves these names from its module globals during
# construction. Replace only the platform-specific components, leaving model
# structure, cache specifications and weight mapping in upstream vLLM.
upstream_indexer.apply_qsa_rope = apply_qsa_rope
upstream_indexer.QSACompressedKeyCache = AscendQSACompressedKeyCache
upstream_qsa.QSAIndexer = AscendQSAIndexer
upstream_qsa.Qwen4ExpQSAImpl = AscendQSAImpl  # type: ignore[attr-defined]
upstream_qsa.Qwen4ExpQSABackend = AscendQSABackend  # type: ignore[attr-defined]


# Indexer-cache descriptors use the same block-outermost layout as main QSA KV.
# Their physical block stride is honored by the runner, so no compact copy is
# required before LightningIndexer or the Triton QSA selector consumes them.
QSAIndexerBackend.uses_descriptor_cache_view = True


class AscendPCPQSAIndexerMetadataBuilder(QSAIndexerMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        # Read metadata addresses the local prefill segments. Write
        # metadata needs separate buffers and the original requests.
        local_config = copy(vllm_config)
        local_config.scheduler_config = copy(vllm_config.scheduler_config)
        local_config.scheduler_config.max_num_seqs *= 2
        super().__init__(kv_cache_spec, layer_names, local_config, device)
        self.write_builder = QSAIndexerMetadataBuilder(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        context = common_attn_metadata.pcp_context
        full_pcp_graph = context is not None and common_attn_metadata.graph_pad_size >= 0
        if full_pcp_graph:
            # Keep TopK and GBSA at the captured local extent. The upstream
            # metadata builder gives unmapped query rows a logical position of -1.
            query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
            if common_attn_metadata.num_actual_tokens == 0:
                # The empty rank's placeholder request has padded offsets.
                query_start_loc_cpu = torch.zeros_like(query_start_loc_cpu)
            common_attn_metadata = common_attn_metadata.replace(
                num_actual_tokens=common_attn_metadata.graph_pad_size,
                query_start_loc_cpu=query_start_loc_cpu,
                _token_to_req_indices_cache=None,
            )
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if context is not None and (full_pcp_graph or context.local_token_indices is not None):
            group = common_attn_metadata.pcp_cache_group_idx
            batch = context.global_batch
            num_write_tokens = batch.num_tokens_after_padding if full_pcp_graph else batch.num_tokens
            num_write_reqs = batch.num_reqs_after_padding if full_pcp_graph else batch.num_reqs
            global_common = get_sfa_pcp_global_metadata(common_attn_metadata, context, group).replace(
                num_actual_tokens=num_write_tokens,
                num_input_tokens=num_write_tokens,
                num_reqs=num_write_reqs,
                seq_lens=batch.seq_lens[:num_write_reqs],
                query_start_loc=batch.query_start_loc[: num_write_reqs + 1],
                query_start_loc_cpu=torch.from_numpy(batch.query_start_loc_np[: batch.num_reqs + 1]),
                slot_mapping=context.global_slot_mappings[group, :num_write_tokens],
                max_query_len=int(batch.num_scheduled_tokens.max(initial=0)),
                token_to_req=None,
                # The copied metadata can already cache the rank-local layout.
                _num_computed_tokens_cache=None,
                _token_to_req_indices_cache=None,
            )
            metadata.pcp_context = context
            metadata.write_metadata = self.write_builder.build(common_prefix_len, global_common, fast_build)
        return metadata


class AscendPCPQSAIndexerBackend(QSAIndexerBackend):
    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_builder_cls() -> type[AscendPCPQSAIndexerMetadataBuilder]:
        return AscendPCPQSAIndexerMetadataBuilder


class AscendPCPQSARawKeyCache(QSARawKeyCache):
    def get_attn_backend(self) -> type[AscendPCPQSAIndexerBackend]:
        return AscendPCPQSAIndexerBackend


class AscendPCPQSACompressedKeyBackend(AscendPCPQSAIndexerBackend):
    selects_kernel_blocks_per_attention_group = True

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_PCP_COMPRESSED_KEY_ASCEND"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        # A 512-token kernel block contains 128 keys at 4:1 compression.
        return [QSA_INDEXER_KERNEL_BLOCK_SIZE]


class AscendPCPQSACompressedKeyCache(qsa_indexer.QSACompressedKeyCache):
    def get_attn_backend(self) -> type[AscendPCPQSAIndexerBackend]:
        block_size = self.cache_config.block_size
        if block_size and block_size % QSA_INDEXER_KERNEL_BLOCK_SIZE == 0:
            return AscendPCPQSACompressedKeyBackend
        return AscendPCPQSAIndexerBackend


class AscendQwen4ExpQSAAttention(upstream_qsa.Qwen4ExpQSAAttention):
    """Qwen4Exp QSA owner bound to the Ascend implementation."""

    _groups_per_query = 0
    _index_width = 0

    def __init__(self, *, vllm_config: VllmConfig, **kwargs) -> None:
        if vllm_config.parallel_config.prefill_context_parallel_size == 1:
            super().__init__(vllm_config=vllm_config, **kwargs)
            if vllm_config.parallel_config.world_size == 1:
                self._groups_per_query = self._decode_groups()
                if self._groups_per_query and vllm_config.lora_config is None:
                    self._merge_projections(kwargs.get("quant_config"))
            # Rebind as each layer is constructed to limit live allocations.
            share_topk_buffer(self)
            return
        # Upstream constructs token-local projections and cache owners. The
        # Ascend forward and metadata builders handle the PCP layout.
        local_config = copy(vllm_config)
        local_config.parallel_config = copy(vllm_config.parallel_config)
        local_config.parallel_config.prefill_context_parallel_size = 1
        super().__init__(vllm_config=local_config, **kwargs)
        # The raw/compressed cache owners were built by the same local constructor.
        self.indexer.configure_pcp_cache_backends(vllm_config)

    def _merge_projections(self, quant_config) -> None:
        from vllm_ascend.quantization.methods.w8a8 import AscendW8A8DynamicLinearMethod

        # At TP=1 the indexer and attention projections see the same rows.
        # Dynamic W8A8 also gives them identical input scales.
        main, side = self.qkv_proj, self.indexer.index_qk_proj
        if any(
            type(getattr(m.quant_method, "quant_method", None)) is not AscendW8A8DynamicLinearMethod
            for m in (main, side)
        ):
            return
        self._index_width = side.output_size
        self.qkv_proj = MergedColumnParallelLinear(
            main.input_size,
            [*main.output_sizes, self._index_width],
            bias=False,
            params_dtype=main.params_dtype,
            quant_config=quant_config,
            prefix=main.prefix,
        )
        del self.indexer.index_qk_proj

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def shards():
            for name, weight in weights:
                if name.startswith("indexer.index_qk_proj."):
                    name = name.replace("indexer.index_qk_proj.", "qkv_proj.", 1)
                    weight = weight.detach()
                    weight.shard_id = 3
                elif name.startswith("qkv_proj.") and isinstance(getattr(weight, "shard_id", None), str):
                    shard = weight.shard_id
                    weight = weight.detach()
                    weight.shard_id = {"q": 0, "k": 1, "v": 2}[shard]
                yield name, weight

        return AutoWeightsLoader(self).load_weights(shards() if self._index_width else weights)

    def _decode_groups(self) -> int:
        """Number of complete compression groups supported by the A2 tiled decoder."""
        index = self.indexer
        if not self.use_fused_qsa_prepare or not hasattr(torch.ops._C_ascend, "qsa_decode"):
            return 0
        if not (
            self.attn_output_gate
            and _supports_interleaved_mrope(self.rotary_emb)
            and index.raw_key_cache.cache_rope_positions
        ):
            return 0
        # The index tile has four 128-wide heads and one compressed key.
        if (index.index_n_heads, index.index_kv_heads, index.index_head_dim, index.compress_ratio) != (4, 1, 128, 4):
            return 0
        if self.head_dim != 256 or not 1 <= self.num_kv_heads <= 64 or self.num_heads != 8 * self.num_kv_heads:
            return 0
        groups, tail = divmod(index.token_topk, index.compress_ratio)
        # 64 scores per vector repeat. The final reduction fits 20 splits.
        limit = index.token_topk + index.compress_ratio - 1
        return groups if not tail and groups % 64 == 0 and limit <= _MAX_RANKED_TOKENS else 0

    def _can_prepare_batch(self, main, raw, compressed, rows: int) -> bool:
        if self.indexer.skip_topk or main.max_query_len < 1 or getattr(raw, "pcp_context", None) is not None:
            return False
        if main.qsa_request_plan is None:
            # Uniform decode uses one grid entry per query head.
            if rows != main.num_actual_tokens or rows != main.max_query_len * raw.seq_lens.numel():
                return False
            capacity = self.indexer.raw_key_cache.kv_cache.size(1)
            if main.max_query_len + self.indexer.compress_ratio - 1 > capacity:
                return False
            workers = self.num_heads
        else:
            # Two additional workers prepare the four index heads and ring.
            workers = cdiv(self.num_heads, _PREPARE_HEADS) + cdiv(self.num_kv_heads, _PREPARE_HEADS) + 2
        key, value = self.kv_cache
        return (
            0 < main.num_actual_tokens <= rows
            and rows * workers <= _MAX_VECTOR_BLOCKS
            and raw.seq_lens.numel() == compressed.seq_lens.numel()
            and main.slot_mapping.dtype == torch.int32
            and key.dtype == value.dtype == self.indexer.compressed_key_cache.kv_cache.dtype == torch.bfloat16
            and key.stride() == value.stride()
            and key.stride()[1:] == (self.kv_size, self.head_dim, 1)
            and compressed.block_table.size(1) <= 1 << 16
        )

    def can_decode_uniform_batch(self, main, raw, compressed) -> bool:
        """Skip the GBSA schedule only when all rows use paged decode."""
        return bool(
            self._groups_per_query
            and main.qsa_request_plan is None
            and self._can_prepare_batch(main, raw, compressed, main.num_actual_tokens)
        )

    def _prepare_paged_qsa(self, hidden_states, positions, qkv, gate, side, main, raw, compressed):
        # The prepared main and index queries share the current MRoPE row.
        # Write the public selection buffer as usual so MTP can reuse it.
        index = self.indexer
        key, value = self.kv_cache
        compressed_cache = index.compressed_key_cache.kv_cache
        if side is None:
            side, _ = index.index_qk_proj(hidden_states)
        if positions.ndim == 1:
            # Text drafts have a single position per token and no target
            # MRoPE buffer. Reload all three equal axes during graph replay.
            positions = positions.expand(3, -1)
            rope = qkv.new_empty((*positions.shape, self.rotary_emb.rotary_dim))
            gather_rotary_rows(self.rotary_emb._match_cos_sin_cache_dtype(qkv), positions, rope)
        else:
            rope = self.rotary_emb._prepared_cos_sin
        rows = main.num_actual_tokens
        uniform = main.qsa_request_plan is None
        if not uniform:
            # Only the last ring-sized suffix has writable raw slots. Finish
            # compression before any of its keys can overwrite an older one.
            index._update_and_compress(
                side[:rows, -index.index_head_dim :].unsqueeze(1),
                positions[..., :rows],
                raw,
                compressed,
                store_raw=False,
            )
        q, iq = torch.ops._C_ascend.qsa_prepare(
            qkv,
            side,
            self.q_norm.weight,
            self.k_norm.weight,
            index.q_layernorm.weight,
            rope,
            main.slot_mapping[:rows],
            key,
            value,
            gate,
            self.q_norm.variance_epsilon,
            index.q_layernorm.variance_epsilon,
            positions,
            index.raw_key_cache.kv_cache,
            raw.slot_mapping,
            compressed_cache,
            compressed.slot_mapping,
            index.rotary_emb._match_cos_sin_cache_dtype(side),
            index.k_layernorm.weight,
            index.k_layernorm.variance_epsilon,
            main.max_query_len if uniform else 0,
        )
        return q, iq

    def _decode_pages(self, q, iq, main, raw, compressed, output) -> None:
        selected = self.topk_indices_buffer[: main.num_actual_tokens]
        key, value = self.kv_cache
        compressed_cache = self.indexer.compressed_key_cache.kv_cache
        requests = raw.seq_lens.numel()
        groups = self._groups_per_query
        torch.ops._C_ascend.qsa_index(
            iq,
            compressed_cache,
            compressed.block_table[:requests],
            compressed.seq_lens,
            compressed.query_start_loc[: requests + 1],
            groups,
            selected,
        )
        with attention_transfer_window():
            torch.ops._C_ascend.qsa_decode(
                q, key, value, selected[:, :groups], raw.seq_lens, main.block_table[:requests], output
            )

    def _main_fused_norm_rope_eligible(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> bool:
        return bool(
            self.attn_output_gate
            and qkv.ndim == 2
            and qkv.is_contiguous()
            and qkv.dtype == torch.bfloat16
            and qkv.shape[1] == 2 * self.q_size + 2 * self.kv_size
            and self.num_heads > 0
            and self.num_kv_heads > 0
            and self.head_dim == 256
            and _supports_interleaved_mrope(self.rotary_emb)
            and positions.ndim in (1, 2)
            and (positions.ndim == 1 or positions.shape[0] == 3)
        )

    def _project_qkv_gate(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        # Preserve the MTP fallback until draft FULL-graph replay is validated
        # separately. Removing the gathered temporary alone does not establish
        # draft-model state parity.
        # ForwardContext has no draft-model flag. The layer name is fixed when
        # the target or MTP model is built and remains stable during graph replay.
        if self.layer_name.startswith("mtp."):
            return super()._project_qkv_gate(qkv, positions)
        if not self._main_fused_norm_rope_eligible(qkv, positions):
            # Graph warmup and high-TP execution can use padded or locally
            # sharded projection geometry outside the fused kernel ABI.
            # Preserve correctness through the portable upstream path.
            return super()._project_qkv_gate(qkv, positions)

        # Gather directly from the stable rotary cache using the current graph
        # inputs; padded rows are clamped inside the kernel.
        cache = self.rotary_emb._match_cos_sin_cache_dtype(qkv)  # noqa: SLF001
        return torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
            qkv=qkv,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            cos_sin=cache,
            positions=positions,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            eps=self.q_norm.variance_epsilon,
            mrope_section=list(self.rotary_emb.mrope_section),
            is_interleaved=self.rotary_emb.mrope_interleaved,
            rope_dim=self.rotary_emb.rotary_dim,
            has_gate=True,
        )

    def bind_kv_cache(self, kv_cache: QSAKVCache) -> None:
        self.kv_cache = kv_cache

    def _run_qsa(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor | None,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor,
        qkv: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            if gate is not None:
                gate.zero_()
            return
        main_metadata = metadata[self.layer_name]
        if not _qsa_cache_is_bound(self.kv_cache):
            raise RuntimeError("QSA main K/V cache is not bound")
        num_tokens = main_metadata.num_actual_tokens
        # Restore main KV and indexer groups before either cache is updated.
        wait_for_kv_layer_from_connector(self.layer_name)
        side_metadata = metadata[self.indexer.raw_key_cache.prefix]
        if side_metadata.num_actual_tokens != num_tokens:
            raise RuntimeError("QSA main and side metadata token counts disagree")

        side = None
        if qkv is not None and self._index_width:
            qkv, side = qkv.split([2 * (self.q_size + self.kv_size), self._index_width], dim=-1)
        causal = getattr(main_metadata, "qsa_causal", None) is not None
        compressed = (
            metadata[self.indexer.compressed_key_cache.prefix] if qkv is not None and self._groups_per_query else None
        )
        if (
            compressed is not None
            and not causal
            and gate is not None
            and qkv.dtype == torch.bfloat16
            and qkv.stride(-1) == 1
            and positions.dtype == torch.int64
            and positions.size(-1) == qkv.size(0)
            and (positions.ndim == 1 or self.rotary_emb._prepared_cos_sin is not None)
            and self._can_prepare_batch(main_metadata, side_metadata, compressed, qkv.size(0))
        ):
            query, index_query = self._prepare_paged_qsa(
                hidden_states, positions, qkv, gate, side, main_metadata, side_metadata, compressed
            )
            if main_metadata.qsa_request_plan is None:
                self._decode_pages(query, index_query, main_metadata, side_metadata, compressed, output)
                maybe_save_kv_layer_to_connector(self.layer_name, list(self.kv_cache))
                return
            self.indexer._select(index_query[:num_tokens], compressed, self.topk_indices_buffer[:num_tokens])
        else:
            if qkv is not None:
                q, k, v, projected_gate = self._project_qkv_gate(qkv.contiguous(), positions)
                query = q.view(-1, self.num_heads, self.head_dim)
                key = k.view(-1, self.num_kv_heads, self.head_dim)
                value = v.view(-1, self.num_kv_heads, self.head_dim)
                if gate is None or projected_gate is None:
                    raise RuntimeError("Fused QSA preparation requires an output gate")
                gate.copy_(projected_gate.view_as(gate))
            if query is None or key is None or value is None:
                raise RuntimeError("QSA preparation did not produce Q/K/V tensors")
            if causal:
                # Full-prefix FIA skips ranking. Keep index caches up to date
                # for later sparse queries on the same requests.
                token_k = side[:num_tokens, -self.indexer.index_head_dim :].unsqueeze(1)
                self.indexer._update_and_compress(token_k, positions[..., :num_tokens], side_metadata, compressed)
            else:
                selected, _ = self.indexer(
                    hidden_states, positions, self.topk_indices_buffer[:num_tokens], attn=self, projected_qk=side
                )
                if selected.shape != (num_tokens, self.indexer.output_width):
                    raise RuntimeError("QSA indexer returned an invalid selection shape")
            pcp = getattr(side_metadata, "pcp_context", None)
            if pcp is not None:
                key, value = _gather_pcp_cache_rows(
                    torch.stack((key, value), dim=1), pcp, main_metadata.slot_mapping.shape[0]
                ).unbind(dim=1)
            self.impl.do_kv_cache_update(self, key, value, self.kv_cache, main_metadata.slot_mapping)
        with attention_transfer_window():
            self.impl.forward(
                self,
                query,
                self.kv_cache,
                main_metadata,
                output,
                token_to_req=side_metadata.token_to_req,
                logical_positions=side_metadata.logical_positions,
                seq_lens=side_metadata.seq_lens,
            )
        maybe_save_kv_layer_to_connector(self.layer_name, list(self.kv_cache))


__all__ = ["AscendQSAIndexer", "AscendQwen4ExpQSAAttention"]
