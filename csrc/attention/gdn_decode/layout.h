// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../common/include/kernel/a2_decode.h"

namespace a2::gdn {
constexpr int Heads = 32;
constexpr int Dim = 128;
constexpr int Taps = 4;
constexpr int MaxSteps = 4;
constexpr int UpdateElements = Heads / 2 * (8 + 2 * Dim);
constexpr int StateBytes = Dim * Dim * sizeof(float);
static_assert(3 * StateBytes == Hardware::ubSize);
}  // namespace a2::gdn
