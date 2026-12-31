// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"

namespace a2_sort {
using FU = __ubuf__ float*;

// Merge a power-of-two number of sorted 32-element runs.
__aicore__ inline FU merge_lists(FU src, FU dst, int elements) {
  for (int len = 32; len < elements; len *= 4) {
    int ways = len * 2 == elements ? 2 : 4;
    FU addr[4] = {src, src + 2 * len, ways == 4 ? src + 4 * len : src, ways == 4 ? src + 6 * len : src};
    uint64_t lengths = uint64_t(len) * 0x1000100010001ULL;
    uint64_t config = (elements / (len * ways)) | ((ways == 2 ? 3 : 15) << 8);
    vmrgsort4(dst, addr, lengths, config);
    pipe_barrier(PIPE_V);
    auto z = src;
    src = dst;
    dst = z;
  }
  return src;
}
}  // namespace a2_sort
