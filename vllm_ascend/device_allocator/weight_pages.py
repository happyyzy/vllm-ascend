# SPDX-License-Identifier: Apache-2.0
"""Place complete, read-only NPU weight storages in CANN huge pages."""

from collections.abc import Iterable, Iterator

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)
_PAGE_BYTES = 1 << 30
_ALIGNMENT = 512


def _full_pages(weights: Iterable[torch.Tensor]) -> Iterator[list[torch.Tensor]]:
    # Keep parameter order within each size class. Deduplicate tied parameters
    # and leave views on larger backing allocations in their original storage.
    pending = [
        w
        for w in dict.fromkeys(weights)
        if w.device.type == "npu"
        and 0 < w.nbytes <= _PAGE_BYTES
        and w.nbytes % _ALIGNMENT == 0
        and w.nbytes == w.untyped_storage().nbytes()
    ]
    pending.sort(key=lambda w: w.nbytes, reverse=True)
    while pending:
        page, rest = [], []
        space = _PAGE_BYTES
        for weight in pending:
            if weight.nbytes <= space:
                page.append(weight)
                space -= weight.nbytes
            else:
                rest.append(weight)
        if not space:
            yield page
        pending = rest


def pack_weight_pages(weights: Iterable[torch.Tensor]) -> None:
    """Migrate a page at a time before capture, keeping parameter identity."""
    if not hasattr(torch.ops._C_ascend, "pack_weight_page"):
        return
    pages = 0
    for group in _full_pages(weights):
        packed = torch.ops._C_ascend.pack_weight_page(group)
        if not packed:
            break  # This device has no more 1 GiB pages available.
        for weight, tensor in zip(group, packed, strict=True):
            weight.data = tensor
        pages += 1
    if pages:
        logger.info("Placed %d GiB of weights in CANN-managed 1 GiB pages", pages)
