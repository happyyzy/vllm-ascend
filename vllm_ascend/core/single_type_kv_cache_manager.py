# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend allocation notifications for circular state sharing physical pages."""

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import KVCacheSpec


class AscendCircularBufferManager(CircularBufferManager):
    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        block_pool: BlockPool,
        enable_caching: bool,
        kv_cache_group_id: int,
        scheduler_block_size: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
        needs_kv_cache_zeroing: bool = False,
        max_admission_blocks_per_request: int | None = None,
    ) -> None:
        super().__init__(
            kv_cache_spec,
            block_pool,
            enable_caching,
            kv_cache_group_id,
            scheduler_block_size,
            dcp_world_size,
            pcp_world_size,
            needs_kv_cache_zeroing,
            max_admission_blocks_per_request,
        )
        # Ascend zeroes every physical backing of a recycled block ID. Ring
        # allocations must report IDs too, even when the last owner was an
        # attention group. The upstream ring manager excludes these IDs.
        self._record_new_block_ids = needs_kv_cache_zeroing


class QsaRingManager(CircularBufferManager):
    """Use the ring region's own block IDs without reserving full KV pages."""

    def __init__(self, kv_cache_spec: KVCacheSpec, block_pool: BlockPool, **kwargs) -> None:
        ring_pool = BlockPool(
            block_pool.num_gpu_blocks, enable_caching=False, hash_block_size=block_pool.hash_block_size
        )
        super().__init__(kv_cache_spec, block_pool=ring_pool, **kwargs)

    def get_num_blocks_to_allocate(self, request_id: str, *args, **kwargs) -> int:
        if self.req_to_blocks.get(request_id) or self.block_pool.get_num_free_blocks():
            return 0
        # Admission uses the shared pool's free count, which excludes its null block.
        return self.block_pool.num_gpu_blocks

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self.block_pool.free_blocks(super().pop_blocks_for_free(request_id))
        return []
