// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../common/include/kernel/a2_decode.h"

namespace a2::qsa {
constexpr int HeadDim = 256;
constexpr int QueryHeadsPerKV = 8;
constexpr int PageTokens = 128;
constexpr int IndexHeads = 4;
constexpr int IndexDim = 128;
constexpr int Compress = 4;
constexpr int IndexPage = PageTokens / Compress;
constexpr int MaxKVHeads = 64;
constexpr int HeadsPerTile = 16;
constexpr int TileTokens = 3 * VectorLanes;
constexpr int ReductionHeads = 4;
constexpr int MaxSplits = 20;
constexpr int BankBytes = Hardware::ubSize / 3;
constexpr int MergePages = BankBytes / (2 * IndexPage * sizeof(float));
constexpr int MaxRankedGroups = BankBytes / (8 * sizeof(float));

static_assert(ReductionHeads * MaxSplits * TileTokens * sizeof(float) <= BankBytes);
static_assert(ReductionHeads * MaxSplits * HeadDim * sizeof(float) <= Hardware::ubSize / 2);
static_assert(MaxSplits * ReductionHeads * TileTokens / VectorLanes <= 255);
}  // namespace a2::qsa
