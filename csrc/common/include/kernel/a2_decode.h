// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "hardware.h"

namespace a2 {
using Hardware = HardwareInfo<ArchType::ASCEND_V220>;
constexpr int MaxBlocks = (1 << 16) - 1;
constexpr int VectorLanes = 64;  // FP32 values per repeat.
constexpr int RowChannels = VectorLanes * VectorLanes;
constexpr int ScaleColumns = Hardware::ubSize / (3 * sizeof(float) + 2 * sizeof(uint16_t));
constexpr int L0Half = Hardware::l0ASize / 2;
constexpr int L1Half = Hardware::l1Size / 2;
constexpr int AccumulatorHalf = Hardware::l0CSize / 2;

}  // namespace a2
