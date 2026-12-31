// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "../cube_grid.h"
#include "layout.h"

extern "C" void w4a8_decode_run(void* stream, int tokens, int experts, int cores, bool grouped, void** params);
extern "C" void w8a8_decode_run(void* stream, int tokens, int experts, int cores, bool grouped, void** params);
extern "C" void run_router_top8(void* stream, int rows, int n, float* x, float* w, int* e);
namespace {
using Tensor = at::Tensor;
template <bool Split>
Tensor routed_decode(const Tensor& x, const Tensor& ids, const Tensor& probs, const Tensor& w13, const Tensor& s13,
                   const Tensor& b13, const Tensor& w2, const Tensor& s2, const Tensor& b2, bool overlap) {
  const int64_t rows = x.size(0), experts = w13.size(0);
  constexpr auto hidden = a2::moe::Hidden, inner = a2::moe::Intermediate, topk = a2::moe::TopK;
  auto cores = a2::cube_count(x);
  if (overlap) cores -= a2::shared_expert_cores(cores, rows);
  // Amortize per-expert grouping once there is more than one route
  // per available Cube core.
  const bool grouped = rows * topk > cores;
  TORCH_CHECK(rows > 0 && rows * topk <= a2::moe::RouteCapacity && experts >= topk &&
                  (!grouped || experts <= a2::moe::ExpertCount) && x.sizes() == at::IntArrayRef({rows, hidden}) &&
                  x.scalar_type() == at::kBFloat16,
              "Expected BF16 decode rows");
  TORCH_CHECK(ids.sizes() == at::IntArrayRef({rows, topk}) && ids.scalar_type() == at::kInt &&
                  probs.sizes() == ids.sizes() && probs.scalar_type() == at::kFloat,
              "Expected top-8 IDs and scores");
  constexpr int lanes = Split ? 8 : 1;
  constexpr auto dtype = Split ? at::kInt : at::kChar;
  TORCH_CHECK(w13.sizes() == at::IntArrayRef({experts, hidden, 2 * inner / lanes}) &&
                  w2.sizes() == at::IntArrayRef({experts, inner, hidden / lanes}) && w13.scalar_type() == dtype &&
                  w2.scalar_type() == dtype,
              "Expected packed expert weights");
  TORCH_CHECK(s13.numel() == experts * 2 * inner && s2.numel() == experts * hidden, "Invalid expert scale lengths");
  if constexpr (Split) {
    TORCH_CHECK(b13.numel() == s13.numel() && b2.numel() == s2.numel() && s13.scalar_type() == at::kLong &&
                    s2.scalar_type() == at::kLong && b13.scalar_type() == at::kFloat && b2.scalar_type() == at::kFloat &&
                    b13.device() == x.device() && b2.device() == x.device() && b13.is_contiguous() && b2.is_contiguous(),
                "Invalid INT4 scales or bias corrections");
  } else {
    using at_npu::native::custom_ops::get_npu_format;
    TORCH_CHECK(s13.scalar_type() == at::kFloat && s2.scalar_type() == at::kBFloat16 &&
                    get_npu_format(w13) == ACL_FORMAT_FRACTAL_NZ && get_npu_format(w2) == ACL_FORMAT_FRACTAL_NZ,
                "Expected NZ INT8 weights and FP32/BF16 channel scales");
  }
  for (auto tensor : {&x, &ids, &probs, &w13, &s13, &w2, &s2}) {
    TORCH_CHECK(tensor->device() == x.device() && tensor->is_contiguous(), "Expected contiguous inputs on one NPU");
  }
  auto out = at::empty_like(x);
  // Two packed projections and their dequantized outputs share space.
  int64_t bytes = rows * (topk * (inner + 4 * hidden + 32) + 32);
  if (grouped) {
    // Keep the A8 input separate while activation overlaps later routes.
    bytes += rows * hidden;
    // Keys, inverse permutation and tile descriptors, with an aligned header.
    bytes += rows * topk * 3 * sizeof(int32_t) + 32;
  }
  auto buf = at::empty({bytes}, x.options().dtype(at::kByte));
  auto stream = c10_npu::getCurrentNPUStream().stream();
  void* sync = nullptr;
  if (grouped) {
    TORCH_CHECK(aclrtGetHardwareSyncAddr(&sync) == ACL_SUCCESS,
                "Cannot obtain the Cube/vector synchronization address");
  }
  // INT4 applies weight scales in FIXPIPE, then corrects the split input in
  // the vector epilogue. INT8 applies scales directly to the INT32 sums there.
  std::array<void*, 12> params = {
      x.data_ptr(), ids.data_ptr(), probs.data_ptr(), w13.data_ptr(), Split ? s13.data_ptr() : nullptr,
      (Split ? b13 : s13).data_ptr(), w2.data_ptr(), Split ? s2.data_ptr() : nullptr,
      (Split ? b2 : s2).data_ptr(), out.data_ptr(), buf.data_ptr(), sync};
  at_npu::native::OpCommand::RunOpApiV2(Split ? "W4A8RoutedDecode" : "W8A8RoutedDecode", [=]() mutable -> int {
    auto run = Split ? w4a8_decode_run : w8a8_decode_run;
    run(stream, rows, experts, cores, grouped, params.data());
    return 0;
  });
  return out;
}

Tensor w8a8_decode(const Tensor& x, const Tensor& ids, const Tensor& probs, const Tensor& w13, const Tensor& s13,
                   const Tensor& w2, const Tensor& s2, bool overlap) {
  return routed_decode<false>(x, ids, probs, w13, s13, {}, w2, s2, {}, overlap);
}

std::tuple<Tensor, Tensor> router_top8_meta(const Tensor& x) {
  return {at::empty_symint({x.sym_size(0), a2::moe::TopK}, x.options()),
          at::empty_symint({x.sym_size(0), a2::moe::TopK}, x.options().dtype(at::kInt))};
}
std::tuple<Tensor, Tensor> router_top8(const Tensor& x) {
  auto rows = x.size(0), n = x.size(1);
  TORCH_CHECK(x.dim() == 2 && rows > 0 && rows <= a2::MaxBlocks && x.is_contiguous() && x.scalar_type() == at::kFloat &&
                  n >= a2::moe::TopK && n <= a2::moe::ExpertCount && n % a2::moe::TopK == 0,
              "Expected aligned rows of up to 256 FP32 logits");
  auto [weights, ids] = router_top8_meta(x);
  auto stream = c10_npu::getCurrentNPUStream().stream();
  auto xp = x.data_ptr<float>(), wp = weights.data_ptr<float>();
  auto ip = ids.data_ptr<int>();
  at_npu::native::OpCommand::RunOpApiV2("RouterTop8", [=]() -> int {
    run_router_top8(stream, rows, n, xp, wp, ip);
    return 0;
  });
  return {weights, ids};
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("route_top8(Tensor logits) -> (Tensor, Tensor)");
  ops.impl("route_top8", at::kPrivateUse1, router_top8);
  ops.impl("route_top8", at::kMeta, router_top8_meta);
  ops.def(
      "w8a8_routed_decode(Tensor x, Tensor ids, Tensor probs, Tensor w13, Tensor s13, Tensor w2, Tensor s2, "
      "bool overlap=False) -> Tensor");
  ops.impl("w8a8_routed_decode", at::kPrivateUse1, w8a8_decode);
  ops.impl("w8a8_routed_decode", at::kMeta,
           [](const Tensor& x, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
              bool) { return at::empty_like(x); });
  ops.def(
      "w4a8_routed_decode(Tensor x, Tensor ids, Tensor probs, Tensor w13, Tensor s13, Tensor b13, Tensor w2, Tensor "
      "s2, Tensor b2, bool overlap=False) -> Tensor");
  ops.impl("w4a8_routed_decode", at::kPrivateUse1, routed_decode<true>);
  ops.impl("w4a8_routed_decode", at::kMeta,
           [](const Tensor& x, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
              const Tensor&, const Tensor&, bool) { return at::empty_like(x); });
}
