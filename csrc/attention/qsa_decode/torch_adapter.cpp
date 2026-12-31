// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include "../../gmm/cube_grid.h"
#include "layout.h"

namespace layout = a2::qsa;
extern "C" void run_qsa_decode(void* stream, int groups, int splits, int64_t stride, int cols, int pages, int kv,
                               int rows, int pitch, int blocks, int queries, void** args);
namespace {
using Tensor = at::Tensor;

void qsa(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& idx, const Tensor& len, const Tensor& tab,
         const Tensor& output) {
  constexpr int dim = layout::HeadDim, tile = layout::TileTokens;
  const auto kv = k.size(2), pages = k.size(0), rows = q.size(0);
  TORCH_CHECK(rows > 0 && kv > 0 && kv <= layout::MaxKVHeads && rows * kv * layout::QueryHeadsPerKV <= a2::MaxBlocks &&
                  pages > 0 && q.sizes() == at::IntArrayRef({rows, kv * layout::QueryHeadsPerKV, dim}) &&
                  q.is_contiguous(),
              "QSA decode requires queries with eight heads per KV head");
  TORCH_CHECK(k.sizes() == at::IntArrayRef({pages, layout::PageTokens, kv, dim}) && k.sizes() == v.sizes() &&
                  k.strides() == v.strides() && k.stride(1) == kv * dim && k.stride(2) == dim && k.stride(3) == 1,
              "Expected matching paged KV layouts");
  for (auto t : {&q, &k, &v})
    TORCH_CHECK(t->scalar_type() == at::kBFloat16 && t->device() == q.device(), "Expected BF16 on a single device");
  auto groups = idx.size(-1), cols = tab.size(1);
  const auto splits = (groups * 4 + 3 + tile - 1) / tile;
  TORCH_CHECK(groups > 0 && splits <= layout::MaxSplits && len.numel() > 0 && rows % len.numel() == 0 && cols > 0 &&
                  tab.size(0) == len.numel(),
              "Invalid QSA metadata");
  TORCH_CHECK(idx.sizes() == at::IntArrayRef({rows, groups}) && idx.stride(1) == 1 && idx.scalar_type() == at::kInt &&
                  idx.device() == q.device(),
              "Expected an INT32 index row per request");
  TORCH_CHECK(output.sizes() == q.sizes() && output.is_contiguous() && output.device() == q.device() &&
                  output.scalar_type() == q.scalar_type(),
              "Expected a contiguous query-shaped output");
  for (auto t : {&len, &tab})
    TORCH_CHECK(t->scalar_type() == at::kInt && t->is_contiguous() && t->device() == q.device(),
                "Expected contiguous INT32 metadata on the query device");
  const auto blocks = std::min(a2::cube_count(q), rows * kv * splits);
  const auto pitch = idx.stride(0), queries = rows / len.numel();
  auto partial = at::empty({rows * kv * layout::QueryHeadsPerKV, splits, dim}, q.options().dtype(at::kFloat));
  auto prob = at::empty({rows * kv * layout::QueryHeadsPerKV, splits, tile}, q.options());
  auto stream = c10_npu::getCurrentNPUStream().stream();
  auto stride = k.stride(0);
  std::array<void*, 9> params = {q.data_ptr(),   k.data_ptr(),       v.data_ptr(),    idx.data_ptr(),   len.data_ptr(),
                                 tab.data_ptr(), partial.data_ptr(), prob.data_ptr(), output.data_ptr()};
  at_npu::native::OpCommand::RunOpApiV2("QsaDecode", [=]() mutable -> int {
    run_qsa_decode(stream, groups, splits, stride, cols, pages, kv, rows, pitch, blocks, queries, params.data());
    return 0;
  });
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("qsa_decode(Tensor q, Tensor k, Tensor v, Tensor idx, Tensor len, Tensor tab, Tensor(a!) out) -> ()");
  ops.impl("qsa_decode", at::kPrivateUse1, qsa);
  ops.impl(
      "qsa_decode", at::kMeta,
      [](const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&) {});
}

extern "C" void run_qsa_index(void* stream, int blocks, int pages, int64_t stride, int cols, int topk, int width,
                              int rows, int queries, void** p);

namespace {
void index_groups(const Tensor& q, const Tensor& k, const Tensor& table, const Tensor& lengths, const Tensor& starts,
                  int64_t topk, const Tensor& out) {
  auto rows = q.size(0);
  TORCH_CHECK(rows > 0 && rows <= a2::MaxBlocks &&
                  q.sizes() == at::IntArrayRef({rows, layout::IndexHeads, layout::IndexDim}) && q.is_contiguous() &&
                  q.scalar_type() == at::kBFloat16,
              "Expected BF16 index queries with four heads");
  auto pages = k.size(0), stride = k.stride(0), cols = table.size(1);
  TORCH_CHECK(pages > 0 && k.sizes() == at::IntArrayRef({pages, layout::IndexPage, 1, layout::IndexDim}) &&
                  k.stride(1) == layout::IndexDim && k.stride(3) == 1 && k.scalar_type() == at::kBFloat16 &&
                  k.device() == q.device(),
              "Invalid compressed key pages");
  TORCH_CHECK(cols > 0 && cols <= 65536 && table.size(0) == lengths.numel() && lengths.numel() > 0 &&
                  rows % lengths.numel() == 0 && starts.numel() == lengths.numel() + 1 && topk > 0 &&
                  topk <= layout::MaxRankedGroups && topk % a2::VectorLanes == 0 && out.dim() == 2 &&
                  out.size(0) == rows && out.size(1) >= topk + 8 && out.size(1) <= 4 * topk + 3,
              "Invalid index metadata");
  for (auto t : {&table, &lengths, &starts, &out})
    TORCH_CHECK(t->scalar_type() == at::kInt && t->is_contiguous() && t->device() == q.device(),
                "Expected contiguous INT32 metadata on the query device");
  auto blocks = a2::vector_count(q);
  blocks = ((blocks + rows - 1) / rows) * rows;
  auto width = out.size(1), queries = rows / lengths.numel();
  auto scratch = at::empty({rows, cols, 64}, q.options().dtype(at::kFloat));
  auto stream = c10_npu::getCurrentNPUStream().stream();
  std::array<void*, 7> params = {q.data_ptr(),      k.data_ptr(),       table.data_ptr(), lengths.data_ptr(),
                                 starts.data_ptr(), scratch.data_ptr(), out.data_ptr()};
  at_npu::native::OpCommand::RunOpApiV2("QsaIndex", [=]() mutable -> int {
    run_qsa_index(stream, blocks, pages, stride, cols, topk, width, rows, queries, params.data());
    return 0;
  });
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("qsa_index(Tensor q, Tensor k, Tensor table, Tensor lengths, Tensor starts, int topk, Tensor(a!) out) -> ()");
  ops.impl("qsa_index", at::kPrivateUse1, index_groups);
  ops.impl("qsa_index", at::kMeta,
           [](const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, int64_t, const Tensor&) {});
}

extern "C" void run_qsa_prepare(void* stream, int64_t stride, int pages, int h, int kv, int ih, float eps, float ieps,
                                float comp_eps, int rows, const int64_t* shape, void** p);
namespace {
using Queries = std::tuple<Tensor, Tensor>;
Queries qsa_prepare_meta(const Tensor& qkv, const Tensor& side, const Tensor&, const Tensor&, const Tensor&,
                         const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor& gate, double, double,
                         const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                         const Tensor&, double, int64_t) {
  return {at::empty_like(gate),
          at::empty({side.size(0), side.size(1) / layout::IndexDim - 1, layout::IndexDim}, qkv.options())};
}
Queries qsa_prepare(const Tensor& qkv, const Tensor& side, const Tensor& wq, const Tensor& wk, const Tensor& wi,
                    const Tensor& rope, const Tensor& slots, const Tensor& k, const Tensor& v, const Tensor& gate,
                    double eps, double ieps, const Tensor& positions, const Tensor& ring, const Tensor& raw_slot,
                    const Tensor& compressed, const Tensor& comp_slot, const Tensor& rotary, const Tensor& w_comp,
                    double comp_eps, int64_t queries) {
  const auto rows = qkv.size(0), h = gate.size(1), kv = k.size(2), ih = side.size(1) / layout::IndexDim - 1,
             pages = k.size(0);
  const auto live = std::min(rows, slots.numel());
  constexpr auto tile = layout::HeadsPerTile, dim = layout::HeadDim;
  const auto jobs = 1 + (h + tile - 1) / tile + (kv + tile - 1) / tile + (ih + tile - 1) / tile;
  TORCH_CHECK(h > 0 && kv > 0 && ih > 0 && rows > 0 && rows * jobs <= a2::MaxBlocks &&
                  gate.sizes() == at::IntArrayRef({rows, h, dim}) &&
                  qkv.sizes() == at::IntArrayRef({rows, 2 * dim * (h + kv)}) &&
                  side.sizes() == at::IntArrayRef({rows, layout::IndexDim * (ih + 1)}) && wq.numel() == dim &&
                  wk.numel() == dim && wi.numel() == layout::IndexDim && rope.sizes() == at::IntArrayRef({3, rows, 64}),
              "Invalid QSA head preparation layout");
  for (auto t : {&qkv, &side})
    TORCH_CHECK(t->device() == qkv.device() && t->scalar_type() == at::kBFloat16 && t->stride(1) == 1,
                "Expected channel-contiguous BF16 projection rows");
  for (auto t : {&wq, &wk, &wi, &rope, &gate, &w_comp})
    TORCH_CHECK(t->device() == qkv.device() && t->scalar_type() == at::kBFloat16 && t->is_contiguous(),
                "Expected contiguous BF16 QSA inputs");
  TORCH_CHECK(slots.device() == qkv.device() && live > 0 && slots.is_contiguous() && slots.scalar_type() == at::kInt &&
                  pages > 0 && k.sizes() == at::IntArrayRef({pages, layout::PageTokens, kv, dim}) &&
                  k.sizes() == v.sizes() && k.strides() == v.strides() && k.stride(1) == kv * dim &&
                  k.stride(2) == dim && k.stride(3) == 1 && k.scalar_type() == at::kBFloat16 &&
                  v.scalar_type() == k.scalar_type() && k.device() == qkv.device() && v.device() == k.device(),
              "Expected paged BF16 K/V and an int32 slot");
  TORCH_CHECK(ring.dim() == 4 && ring.size(0) > 0 && queries >= 0 &&
                  (!queries || (live == rows && rows % queries == 0)) && ring.size(1) >= queries + 3 &&
                  ring.size(1) % 4 == 0 && ring.size(2) == 1 && ring.size(3) == 140 && ring.stride(3) == 1 &&
                  ring.stride(1) >= 140 && ring.stride(1) % 4 == 0 &&
                  compressed.sizes() == at::IntArrayRef({compressed.size(0), layout::IndexPage, 1, layout::IndexDim}) &&
                  compressed.stride(1) == layout::IndexDim && compressed.stride(3) == 1 && rotary.dim() == 2 &&
                  rotary.size(0) > 0 && rotary.size(1) == 64 && rotary.stride(0) == 64 && rotary.stride(1) == 1 &&
                  w_comp.numel() == layout::IndexDim,
              "Invalid QSA compressed cache layout");
  for (auto t : {&ring, &compressed, &rotary})
    TORCH_CHECK(t->device() == qkv.device() && t->scalar_type() == at::kBFloat16, "Invalid QSA cache dtype or device");
  for (auto t : {&positions, &raw_slot, &comp_slot})
    TORCH_CHECK(
        t->device() == qkv.device() && t->scalar_type() == at::kLong && t->numel() >= live && t->stride(-1) == 1,
        "Invalid QSA ring coordinates");
  TORCH_CHECK(positions.sizes() == at::IntArrayRef({3, rows}), "Expected 3-axis MRoPE positions");
  auto [q, iq] = qsa_prepare_meta(qkv, side, wq, wk, wi, rope, slots, k, v, gate, eps, ieps, positions, ring, raw_slot,
                                  compressed, comp_slot, rotary, w_comp, comp_eps, queries);
  std::array<int64_t, 12> shape = {ring.stride(1),
                                   ring.size(1),
                                   ring.stride(0),
                                   ring.size(0),
                                   compressed.stride(0),
                                   compressed.size(0),
                                   positions.stride(0),
                                   rotary.size(0),
                                   qkv.stride(0),
                                   side.stride(0),
                                   queries,
                                   live};
  std::array<void*, 19> params = {qkv.data_ptr(),       side.data_ptr(),   wq.data_ptr(),       wk.data_ptr(),
                                  wi.data_ptr(),        rope.data_ptr(),   slots.data_ptr(),    k.data_ptr(),
                                  v.data_ptr(),         q.data_ptr(),      gate.data_ptr(),     iq.data_ptr(),
                                  positions.data_ptr(), ring.data_ptr(),   raw_slot.data_ptr(), compressed.data_ptr(),
                                  comp_slot.data_ptr(), rotary.data_ptr(), w_comp.data_ptr()};
  auto stream = c10_npu::getCurrentNPUStream().stream();
  auto stride = k.stride(0);
  at_npu::native::OpCommand::RunOpApiV2("QsaPrepare", [=]() mutable -> int {
    run_qsa_prepare(stream, stride, pages, h, kv, ih, eps, ieps, comp_eps, rows, shape.data(), params.data());
    return 0;
  });
  return {q, iq};
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def(
      "qsa_prepare(Tensor qkv, Tensor side, Tensor wq, Tensor wk, Tensor wi, Tensor rope, Tensor slots, Tensor(a!) k, "
      "Tensor(a!) v, Tensor(b!) gate, float eps, float index_eps, Tensor positions, Tensor(c!) ring, Tensor raw_slot, "
      "Tensor(d!) compressed, Tensor comp_slot, Tensor rotary, Tensor w_comp, float comp_eps, int queries=1) -> "
      "(Tensor, Tensor)");
  ops.impl("qsa_prepare", at::kPrivateUse1, qsa_prepare);
  ops.impl("qsa_prepare", at::kMeta, qsa_prepare_meta);
}
