// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/ATen.h>
#include "acl/acl.h"
#include "../common/include/kernel/a2_decode.h"

namespace a2 {
inline int64_t cube_count(const at::Tensor& x) {
  int64_t cores = 0;
  TORCH_CHECK(
      aclGetDeviceCapability(x.device().index(), ACL_DEVICE_INFO_AI_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0,
      "Cannot determine number of Cube cores");
  return cores;
}

inline int64_t vector_count(const at::Tensor& x) {
  int64_t blocks = 0;
  TORCH_CHECK(
      aclGetDeviceCapability(x.device().index(), ACL_DEVICE_INFO_VECTOR_CORE_NUM, &blocks) == ACL_SUCCESS && blocks > 0,
      "Cannot determine number of vector cores");
  return blocks;
}

// One shared INT8 expert and eight INT4 experts of the same width.
// Leave an input panel per gate/up half in flight. A single Cube
// stalls both streams when the routed path saturates the memory bus.
inline int64_t shared_expert_cores(int64_t cores, int64_t rows) {
  constexpr int routed_experts = 8;
  const auto parts = 1 + rows * routed_experts / 2;
  return std::max<int64_t>(2, (cores + parts - 1) / parts);
}
}  // namespace a2
