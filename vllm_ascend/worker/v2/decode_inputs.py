# SPDX-License-Identifier: Apache-2.0
"""Capture device-side input builders alongside the V2 full decode graphs."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any, NamedTuple

import torch
from vllm.config.compilation import CUDAGraphMode


class _CapturedInputs(NamedTuple):
    graph: torch.npu.NPUGraph
    indices: torch.Tensor
    metadata: dict[str, Any]
    inputs: dict[str, Any]


class DecodeInputGraphs:
    """One replay per unpadded decode shape, owned by a model capture.

    Requests can change order at every step. Only the index mapping needs an
    explicit copy. The remaining builders read the runner's live buffers.
    """

    def __init__(self, query_len: int, req_states: Any):
        self.query_len = query_len
        self.req_states = req_states
        self.graphs: dict[int, _CapturedInputs] = {}
        # Outputs stay live during the forward graph, so its temporary
        # allocations must not reuse this pool.
        self.pool = torch.npu.graph_pool_handle()

    def prepare(
        self, batch, mode: CUDAGraphMode, prepare_attn: Callable, prepare_inputs: Callable, *args, **kwargs
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        rows = batch.num_reqs
        uniform = rows * self.query_len == batch.num_tokens == batch.num_tokens_after_padding
        if uniform and mode == CUDAGraphMode.FULL and not batch.has_prefill and not batch.is_dummy:
            captured = self.graphs.get(rows)
            if captured is not None:
                captured.indices.copy_(batch.idx_mapping[:rows], non_blocking=True)
                captured.graph.replay()
                return captured.metadata, captured.inputs

        metadata = prepare_attn(batch, mode, *args, **kwargs)
        if uniform and kwargs.get("for_capture") and rows not in self.graphs:
            if self.query_len > 1:
                # A dummy batch accepts one token. Warm up the live verifier
                # with the previous step's acceptance and aligned state slots.
                batch = replace(batch, num_draft_tokens_per_req=batch.num_scheduled_tokens - 1)
                kwargs["for_capture"] = False
                mode = CUDAGraphMode.FULL
                prepare_attn(batch, mode, *args, **kwargs)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, pool=self.pool, stream=torch.npu.current_stream()):
                live = prepare_attn(batch, mode, *args, **kwargs)
                inputs = prepare_inputs(batch, self.req_states)
            self.graphs[rows] = _CapturedInputs(graph, batch.idx_mapping, live, inputs)
        return metadata, None


class HybridDecodeInputs:
    """Replay device input construction without retaining a request's host state."""

    def init_decode_inputs(self, vllm_config, *, allow_mtp: bool = False) -> None:
        self.input_graphs: DecodeInputGraphs | None = None
        self._replayed_inputs: dict[str, Any] | None = None
        parallel = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        self._local_inputs = (
            parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
            and vllm_config.kv_transfer_config is None
            and (spec is None or (allow_mtp and spec.method == "mtp"))
        )
        self._fixed_acceptance = self._local_inputs and not vllm_config.num_speculative_tokens
        self.input_graph_query_len = vllm_config.num_speculative_tokens + 1 if self._local_inputs else 0

    def prepare_attn(self, input_batch, cudagraph_mode, *args, **kwargs) -> dict[str, Any]:
        self._replayed_inputs = None
        if self.input_graphs is None:
            return super().prepare_attn(input_batch, cudagraph_mode, *args, **kwargs)
        self.attn_metadata, self._replayed_inputs = self.input_graphs.prepare(
            input_batch, cudagraph_mode, super().prepare_attn, super().prepare_inputs, *args, **kwargs
        )
        return self.attn_metadata

    def prepare_inputs(self, input_batch, req_states):
        if self._replayed_inputs is not None:
            return self._replayed_inputs
        return super().prepare_inputs(input_batch, req_states)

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
