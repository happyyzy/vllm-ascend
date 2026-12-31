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
