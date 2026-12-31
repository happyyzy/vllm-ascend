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

"""Ascend V2 model-runner state for Qwen4Exp."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.models.qwen4_exp.amd.model_state import Qwen4ExpModelState
from vllm.triton_utils import HAS_TRITON, triton
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

from vllm_ascend.models.qwen4_exp.input_adapter import (
    Qwen4ExpPreparedInputAdapter,
)
from vllm_ascend.worker.v2.decode_inputs import DecodeInputGraphs
from vllm_ascend.worker.v2.model_states.mamba_hybrid import (
    AscendMambaHybridModelState,
)


class AscendQwen4ExpModelState(Qwen4ExpModelState, AscendMambaHybridModelState):
    """Qwen4Exp state with Ascend attention metadata construction.

    Method resolution order keeps the upstream PLE n-gram buffers and input
    preparation from :class:`Qwen4ExpModelState`, while ``prepare_attn``
    resolves to :class:`AscendMambaHybridModelState`, which builds Ascend
    attention metadata and stores it on the state for FULL aclgraph replay
    (``update_full_graph_params`` reads ``model_state.attn_metadata``).
    """

    _skip_spec_cpu_length_sync: bool
    ngram_context: torch.Tensor
    ple_query_start_loc: torch.Tensor

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.qsa_prepared_input_adapter = Qwen4ExpPreparedInputAdapter(model)
        self._full_graph = False
        self._skip_spec_cpu_length_sync = False
        self.input_graphs: DecodeInputGraphs | None = None
        self._replayed_inputs: dict[str, Any] | None = None
        parallel = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        self._local_inputs = (
            parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
            and vllm_config.kv_transfer_config is None
            and (spec is None or spec.method == "mtp")
        )
        self._fixed_acceptance = self._local_inputs and not vllm_config.num_speculative_tokens
        self.input_graph_query_len = vllm_config.num_speculative_tokens + 1 if self._local_inputs else 0
        if self.uses_ngram_embedding and vllm_config.parallel_config.prefill_context_parallel_size > 1:
            # DualChunkSwap can put two segments of each request on one rank.
            capacity = 2 * self.max_num_reqs
            self.ngram_context = self.ngram_context.new_full(
                (capacity, self.ngram_context_len), self.ngram_eos_token_id
            )
            self.ple_query_start_loc = self.ple_query_start_loc.new_zeros(capacity + 1)

    def prepare_inputs(self, input_batch: Any, req_states: Any) -> dict[str, Any]:
        if self._replayed_inputs is not None:
            return self._replayed_inputs
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if self._full_graph:
            return model_inputs
        # Qwen4Exp's RoPE state expands text positions to the three MRoPE axes.
        # Prepare the same tensor passed to model.forward; using the raw 1-D
        # scheduler positions makes the prepared shape miss and silently falls
        # back to a replay-unsafe gather inside the captured QSA forward.
        positions = model_inputs.get("positions", input_batch.positions)
        self.qsa_prepared_input_adapter.prepare_positions(positions, input_batch.num_tokens_after_padding)
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        positions = model_inputs.get("positions")
        if positions is not None:
            self.qsa_prepared_input_adapter.prepare_positions(positions, num_tokens)
        return model_inputs

    def prepare_attn(self, input_batch, cudagraph_mode, *args, **kwargs) -> dict[str, Any]:
        self._full_graph = cudagraph_mode == CUDAGraphMode.FULL
        self._replayed_inputs = None
        if self.input_graphs is None:
            metadata = super().prepare_attn(input_batch, cudagraph_mode, *args, **kwargs)
        else:
            metadata, self._replayed_inputs = self.input_graphs.prepare(
                input_batch, cudagraph_mode, super().prepare_attn, super().prepare_inputs, *args, **kwargs
            )
            self.attn_metadata = metadata
        if not self._full_graph:
            self.qsa_prepared_input_adapter.prepare_attention_metadata(
                metadata, full_graph=False, kv_lengths=self._prefill_lengths(input_batch)
            )
        return metadata

    def _prefill_lengths(self, batch) -> list[int] | None:
        """FIA accepts exact CPU lengths. Never synchronize speculative batches here."""
        if not self._local_inputs or not batch.has_prefill or batch.is_dummy:
            return None
        lengths = batch.seq_lens_np[: batch.num_reqs]
        # Optimistic lengths are upper bounds. If their sum is the number of
        # scheduled tokens, every request starts at zero. Otherwise let sparse
        # attention consume the rejection-corrected device lengths.
        if self._skip_spec_cpu_length_sync and lengths.sum() != batch.num_tokens:
            return None
        return lengths.tolist()

    def prepare_full_graph_inputs(self, metadata: dict[str, Any], inputs: dict[str, Any]) -> None:
        positions = inputs["positions"]
        self.qsa_prepared_input_adapter.prepare_positions(positions, positions.shape[-1])
        self.qsa_prepared_input_adapter.prepare_attention_metadata(metadata, full_graph=True)

    def preprocess_state(self, input_batch, block_tables, kv_cache_config, num_computed_tokens):
        # With exact local lengths we can prove the running Mamba page did
        # not change. Its previous last token and the current suffix must
        # both fit after the start of the same page.
        if self._fixed_acceptance and self._align_mode and not input_batch.is_dummy:
            last = input_batch.seq_lens_np[: input_batch.num_reqs] - 1
            if (last % self.cache_config.mamba_block_size >= input_batch.num_scheduled_tokens).all():
                return
        super().preprocess_state(input_batch, block_tables, kv_cache_config, num_computed_tokens)

    def postprocess_state(self, idx_mapping, num_sampled, num_computed_tokens=None):
        # Without drafts the acceptance count stays at its initial value
        # of one, including for prompt chunks that sample no token.
        if not self._fixed_acceptance:
            super().postprocess_state(idx_mapping, num_sampled, num_computed_tokens)

    def _uses_global_mamba_pcp(self) -> bool:
        return True

    def _prepare_ngram_context(self, input_batch, req_states):
        if input_batch.pcp is None and input_batch.num_reqs and HAS_TRITON and self.ngram_context.device.type == "npu":
            from vllm_ascend.ops.triton.engram_lookback import _gather_lookback_kernel

            # PLE consumes history in chronological order and pads on the left with EOS.
            tokens = req_states.all_token_ids.gpu
            _gather_lookback_kernel[(self.ngram_context.shape[0],)](
                self.ngram_context,
                input_batch.idx_mapping,
                req_states.num_computed_tokens.gpu,
                tokens,
                tokens.stride(0),
                input_batch.num_reqs,
                DEPTH=self.ngram_context_len,
                BLOCK_DEPTH=triton.next_power_of_2(self.ngram_context_len),
                OLDEST_FIRST=True,
                PAD_VALUE=self.ngram_eos_token_id,
            )
            return self.ngram_context
        if input_batch.pcp is None or getattr(input_batch, "is_dummy", False):
            return super()._prepare_ngram_context(input_batch, req_states)
        num_reqs = input_batch.num_reqs
        context = self.ngram_context[: input_batch.num_reqs_after_padding]
        context.fill_(self.ngram_eos_token_id)
        if num_reqs:
            # Each local segment starts at its own position in the request.
            starts = input_batch.seq_lens[:num_reqs] - input_batch.query_start_loc[: num_reqs + 1].diff()
            indices = starts.long().unsqueeze(1) + self.ngram_context_offsets
            requests = input_batch.idx_mapping[:num_reqs].long().unsqueeze(1)
            history = req_states.all_token_ids.gpu[requests, indices.clamp_min(0)]
            context[:num_reqs].copy_(torch.where(indices >= 0, history, self.ngram_eos_token_id))
        return context

    def initialize_spec_cpu_length_sync(self, runner: Any) -> None:
        """Bind length consumers once, after target and draft KV initialization."""
        from vllm_ascend.models.qwen4_exp.cpu_length_sync import can_skip_qwen_cpu_length_sync

        self._skip_spec_cpu_length_sync = False
        if not can_skip_qwen_cpu_length_sync(runner):
            return
        stream = getattr(runner, "num_computed_tokens_stream", None)
        if stream is None or not callable(getattr(stream, "synchronize", None)):
            return
        # Retire any profiling/previous-initialization copy before dropping
        # both its producer and consumer. This runs once, never per token.
        stream.synchronize()
        self._skip_spec_cpu_length_sync = True

    def can_skip_spec_cpu_length_sync(self) -> bool:
        """Keep the D2H producer and consumer on the same stable decision."""
        return getattr(self, "_skip_spec_cpu_length_sync", False) is True


__all__ = ["AscendQwen4ExpModelState"]
