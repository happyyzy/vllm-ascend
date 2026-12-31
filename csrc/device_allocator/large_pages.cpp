// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <memory>
#include <torch/library.h>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "../aclnn_torch_adapter/NPUBridge.h"

namespace {
using Tensor = at::Tensor;

// Move one complete page at a time, keeping the packed NZ representation
// and a separate storage descriptor for each weight. The last tensor
// referencing a page releases it.
std::vector<Tensor> pack_weight_page(at::TensorList weights) {
  constexpr size_t page_bytes = 1ULL << 30;
  TORCH_CHECK(!weights.empty(), "Expected packed model weights");
  const auto& first = weights.front();
  size_t total = 0;
  for (const auto& w : weights) {
    TORCH_CHECK(w.device() == first.device() && w.is_non_overlapping_and_dense() && w.storage_offset() == 0 &&
                    w.storage().nbytes() == w.nbytes(),
                "Expected complete packed weight tensors on one NPU");
    TORCH_CHECK(w.nbytes() <= page_bytes - total && w.nbytes() % 512 == 0, "Expected aligned page slices");
    total += w.nbytes();
  }
  TORCH_CHECK(total == page_bytes, "Expected a full 1 GiB weight page");
  const c10::DeviceGuard guard(first.device());
  void* base = nullptr;
  if (aclrtMalloc(&base, page_bytes, ACL_MEM_MALLOC_HUGE1G_ONLY) != ACL_SUCCESS) return {};
  std::shared_ptr<void> owner(base, aclrtFree);
  std::vector<Tensor> packed;
  packed.reserve(weights.size());
  TORCH_CHECK(aclrtSynchronizeStream(c10_npu::getCurrentNPUStream().stream()) == ACL_SUCCESS,
              "Weight conversion did not complete");
  auto* ptr = static_cast<char*>(base);
  for (const auto& w : weights) {
    const auto bytes = w.nbytes();
    TORCH_CHECK(aclrtMemcpy(ptr, bytes, w.data_ptr(), bytes, ACL_MEMCPY_DEVICE_TO_DEVICE) == ACL_SUCCESS,
                "Failed to copy packed weights");
    auto tensor = at_npu::native::from_blob(ptr, w.sizes(), w.strides(), [owner](void*) {}, w.options(), w.device());
    vllm_ascend::NPUBridge::GetNpuStorageImplDesc(tensor) = vllm_ascend::NPUBridge::GetNpuStorageImplDesc(w);
    packed.emplace_back(std::move(tensor));
    ptr += bytes;
  }
  return packed;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("pack_weight_page(Tensor[] weights) -> Tensor[]");
  ops.impl("pack_weight_page", at::kPrivateUse1, pack_weight_page);
}
