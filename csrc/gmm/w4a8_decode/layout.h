// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../common/include/kernel/a2_decode.h"

namespace a2::moe {
// An expert is encoded in the low byte of each sort payload. The remaining
// bits store the route position, which is restored during the final combine.
constexpr int Hidden = 2048;
constexpr int Intermediate = 512;
constexpr int TopK = 8;
constexpr int ExpertCount = 1 << 8;
constexpr int ExpertMask = ExpertCount - 1;

// The sort width is a power of two. The largest width fitting ten words per
// route must also leave space for the tile count and a vector mask.
constexpr int RouteCapacity = 4096;
constexpr int SortBytes = (10 * RouteCapacity + 8 + VectorLanes) * sizeof(int);
static_assert(SortBytes <= Hardware::ubSize && 2 * SortBytes > Hardware::ubSize);
}  // namespace a2::moe
