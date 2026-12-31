// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <optional>
#include <torch/library.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "../../gmm/cube_grid.h"
#include "layout.h"

extern "C" void run_gdn_decode(void* stream, int rows, int xs, int as, int bs, int64_t stride, int slots,
                               int index_stride, int64_t cs, int cn, int zs, float eps, int blocks, void** p,
                               int block_size, int steps, bool silu);

extern "C" void materialize_gdn_run(void* stream, int rows, int decodes, int slots, int64_t stride, int step,
                                    float* state, float* updates, int* indices, int* seq_lens, int block_size);

namespace {
using Tensor = at::Tensor;
void check_state(const Tensor& state) {
  constexpr int heads = a2::gdn::Heads, dim = a2::gdn::Dim;
  TORCH_CHECK(state.dim() == 4 && state.size(1) == heads && state.size(2) == dim && state.size(3) == dim &&
                  state.stride(0) >= heads * dim * dim && state.stride(1) == dim * dim && state.stride(2) == dim &&
                  state.stride(3) == 1,
              "Invalid recurrent state layout");
}

void check_updates(const Tensor& state, const Tensor& updates, const Tensor& seq_lens, int64_t rows,
                   int64_t block_size) {
  constexpr int64_t elements = a2::gdn::UpdateElements;
  TORCH_CHECK(block_size > 1 && block_size <= INT_MAX && updates.device() == state.device() &&
                  updates.scalar_type() == at::kFloat &&
                  updates.sizes() == at::IntArrayRef({state.size(0), elements}) && updates.stride(1) == 1 &&
                  updates.stride(0) == state.stride(0) && seq_lens.device() == state.device() &&
                  seq_lens.scalar_type() == at::kInt && seq_lens.numel() >= rows && seq_lens.is_contiguous(),
              "Invalid GDN update records or sequence lengths");
}

void gdn_decode(const Tensor& qkv, const Tensor& a, const Tensor& b, const Tensor& alog, const Tensor& dt,
                const Tensor& state, const Tensor& index, const Tensor& lengths, const Tensor& conv, const Tensor& taps,
                const Tensor& conv_index, const Tensor& gate, const Tensor& gamma, double eps, const Tensor& out,
                const std::optional<Tensor>& updates, const std::optional<Tensor>& seq_lens, int64_t block_size,
                const std::optional<Tensor>& accepted, bool silu) {
  constexpr int heads = a2::gdn::Heads, dim = a2::gdn::Dim, width = 2 * heads * dim;
  const auto rows = qkv.size(0), requests = index.size(0);
  const auto steps = accepted ? index.size(1) : 1;
  // Projection outputs may be views of a packed QKVZ / BA row.
  TORCH_CHECK(rows > 0 && rows * heads <= a2::MaxBlocks && qkv.sizes() == at::IntArrayRef({rows, width}) &&
                  qkv.stride(1) == 1 && a.sizes() == at::IntArrayRef({rows, heads}) && b.sizes() == a.sizes() &&
                  a.stride(1) == 1 && b.stride(1) == 1,
              "Expected 16 key heads and 32 value heads of width 128");
  TORCH_CHECK(gate.sizes() == at::IntArrayRef({rows, heads, dim}) && gate.stride(1) == dim && gate.stride(2) == 1 &&
                  out.sizes() == gate.sizes() && out.is_contiguous() && gamma.numel() == dim && gamma.is_contiguous() &&
                  eps > 0,
              "Invalid GDN output gate or normalization weights");
  TORCH_CHECK(conv.dim() == 3 && conv.size(1) == 2 + steps && conv.size(2) == width && conv.stride(1) == width &&
                  conv.stride(2) == 1 && conv.stride(0) >= (2 + steps) * width &&
                  taps.sizes() == at::IntArrayRef({a2::gdn::Taps, width}) && taps.is_contiguous(),
              "Expected a four-tap convolution with a complete history");
  check_state(state);
  TORCH_CHECK(alog.numel() == heads && dt.numel() == heads && alog.is_contiguous() && dt.is_contiguous(),
              "Invalid per-head gate parameters");
  TORCH_CHECK(requests > 0 && requests <= rows && conv_index.numel() >= requests && conv_index.is_contiguous() &&
                  lengths.numel() >= requests + 1 && lengths.is_contiguous(),
              "Expected indices for each request");
  if (accepted) {
    TORCH_CHECK(!updates && index.dim() == 2 && index.stride(1) == 1 && steps > 1 && steps <= a2::gdn::MaxSteps &&
                    accepted->numel() >= requests && accepted->is_contiguous() && accepted->device() == qkv.device() &&
                    accepted->scalar_type() == at::kInt && rows <= requests * steps && qkv.stride(0) % 16 == 0 &&
                    a.stride(0) % 16 == 0 && b.stride(0) % 16 == 0 && gate.stride(0) % 16 == 0,
                "Invalid verification window");
  } else {
    TORCH_CHECK(index.dim() == 1 && requests == rows, "Expected one state per decode row");
  }
  for (auto t : {&qkv, &a, &b, &conv, &taps, &gate, &gamma, &out})
    TORCH_CHECK(t->device() == qkv.device() && t->scalar_type() == at::kBFloat16, "Expected BF16 on the input device");
  for (auto t : {&state, &dt, &alog})
    TORCH_CHECK(t->device() == qkv.device() && t->scalar_type() == at::kFloat, "Expected FP32 on the input device");
  for (auto t : {&index, &conv_index, &lengths})
    TORCH_CHECK(t->device() == qkv.device() && t->scalar_type() == at::kInt, "Expected INT32 on the input device");

  auto stream = c10_npu::getCurrentNPUStream().stream();
  if (updates) {
    TORCH_CHECK(seq_lens.has_value(), "GDN update records require sequence lengths");
    check_updates(state, *updates, *seq_lens, rows, block_size);
  }
  std::array<void*, 17> params = {qkv.data_ptr(),
                                  a.data_ptr(),
                                  b.data_ptr(),
                                  alog.data_ptr(),
                                  dt.data_ptr(),
                                  state.data_ptr(),
                                  index.data_ptr(),
                                  lengths.data_ptr(),
                                  out.data_ptr(),
                                  conv.data_ptr(),
                                  taps.data_ptr(),
                                  conv_index.data_ptr(),
                                  gate.data_ptr(),
                                  gamma.data_ptr(),
                                  updates ? updates->data_ptr() : nullptr,
                                  seq_lens ? seq_lens->data_ptr() : nullptr,
                                  accepted ? accepted->data_ptr() : nullptr};
  auto xs = qkv.stride(0), as = a.stride(0), bs = b.stride(0), zs = gate.stride(0), is = index.stride(0);
  auto ss = state.stride(0), cs = conv.stride(0), slots = state.size(0), cn = conv.size(0);
  auto blocks = std::min<int64_t>(rows * heads, a2::vector_count(qkv));
  at_npu::native::OpCommand::RunOpApiV2("GdnDecode", [=]() mutable -> int {
    run_gdn_decode(stream, requests, xs, as, bs, ss, slots, is, cs, cn, zs, eps, blocks, params.data(), block_size,
                   steps, silu);
    return 0;
  });
}

void materialize(const Tensor& state, const Tensor& updates, const Tensor& indices, const Tensor& seq_lens,
                 int64_t decodes, int64_t block_size) {
  check_state(state);
  auto rows = indices.numel(), slots = state.size(0), stride = state.stride(0);
  check_updates(state, updates, seq_lens, rows, block_size);
  TORCH_CHECK(indices.dim() == 1 && indices.device() == state.device() && indices.scalar_type() == at::kInt &&
                  decodes >= 0 && decodes <= rows && state.scalar_type() == at::kFloat,
              "Invalid GDN state or row indices");
  if (rows == 0) return;
  auto stream = c10_npu::getCurrentNPUStream().stream();
  auto step = indices.stride(0);
  auto st = state.data_ptr<float>(), rec = updates.data_ptr<float>();
  auto idx = indices.data_ptr<int>(), lens = seq_lens.data_ptr<int>();
  at_npu::native::OpCommand::RunOpApiV2("GdnMaterialize", [=]() -> int {
    materialize_gdn_run(stream, rows, decodes, slots, stride, step, st, rec, idx, lens, block_size);
    return 0;
  });
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def(
      "gdn_decode(Tensor qkv, Tensor a, Tensor b, Tensor a_log, Tensor dt_bias, Tensor(a!) state, "
      "Tensor indices, Tensor lengths, Tensor(b!) conv, Tensor taps, Tensor conv_index, Tensor gate, "
      "Tensor gamma, float eps, Tensor(c!) out, Tensor(d!)? updates=None, Tensor? seq_lens=None, "
      "int block_size=0, Tensor? accepted=None, bool silu=False) -> ()");
  ops.impl("gdn_decode", at::kPrivateUse1, gdn_decode);
  ops.impl("gdn_decode", at::kMeta,
           [](const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
              const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, double,
              const Tensor&, const std::optional<Tensor>&, const std::optional<Tensor>&, int64_t,
              const std::optional<Tensor>&, bool) {});
  ops.def(
      "gdn_materialize(Tensor(a!) state, Tensor(b!) updates, Tensor indices, "
      "Tensor seq_lens, int decodes, int block_size) -> ()");
  ops.impl("gdn_materialize", at::kPrivateUse1, materialize);
  ops.impl("gdn_materialize", at::kMeta,
           [](const Tensor&, const Tensor&, const Tensor&, const Tensor&, int64_t, int64_t) {});
}

extern "C" void project_gates_run(void* stream, int m, int k, int n, void* x, void* w, void* ba, void* y, void* scales,
                                  void* out);
extern "C" void project_quantize_run(void* stream, int rows, int k, int n, void* x, void* w, void* ba, void* y,
                                     void* scale, void* out);
namespace {
using Projected = std::tuple<Tensor, Tensor, Tensor, Tensor>;
Projected project_quantize_meta(const Tensor& x, const Tensor& w) {
  auto m = x.sym_size(0), n = w.sym_size(0);
  return {at::empty_like(x, x.options().dtype(at::kChar)), at::empty_symint({m}, x.options().dtype(at::kFloat)),
          at::empty_symint({m, n}, x.options()), at::empty_symint({m, n / 2, 128}, x.options())};
}
Projected project_quantize(const Tensor& x, const Tensor& w) {
  const auto rows = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(x.dim() == 2 && w.sizes() == at::IntArrayRef({n, k}) && x.scalar_type() == at::kBFloat16 &&
                  w.scalar_type() == at::kBFloat16 && x.device() == w.device(),
              "Expected BF16 activations and gate weights on one NPU");
  using at_npu::native::custom_ops::get_npu_format;
  // One worker per quantized row, plus one per group of four gate channels
  // unless the aligned gate projection can run concurrently on Cube.
  const auto workers = a2::vector_count(x);
  const auto jobs = rows * (n / 4 + 1);
  const bool use_cube = n % 16 == 0 && jobs > workers;
  if (!rows || !(k == 1024 || k == 2048) || !n || n > 128 || n % 4 ||
      (use_cube ? rows > 3 * workers : jobs > 4 * workers) || !x.is_contiguous() || !w.is_contiguous() ||
      get_npu_format(x) != ACL_FORMAT_ND || get_npu_format(w) != ACL_FORMAT_ND) {
    auto [values, scales] = at_npu::native::custom_ops::npu_dynamic_quant(x);
    return {values, scales, at::linear(x, w), at::zeros({rows, n / 2, 128}, x.options())};
  }
  auto [y, scale, ba, out] = project_quantize_meta(x, w);
  auto stream = c10_npu::getCurrentNPUStream().stream();
  auto xp = x.data_ptr(), wp = w.data_ptr(), bp = ba.data_ptr(), yp = y.data_ptr(), sp = scale.data_ptr();
  auto op = out.data_ptr();
  auto launch = use_cube ? project_gates_run : project_quantize_run;
  at_npu::native::OpCommand::RunOpApiV2("ProjectQuantize", [=]() -> int {
    launch(stream, rows, k, n, xp, wp, bp, yp, sp, op);
    return 0;
  });
  return {y, scale, ba, out};
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("gdn_project_quantize(Tensor x, Tensor weight) -> (Tensor, Tensor, Tensor, Tensor)");
  ops.impl("gdn_project_quantize", at::kPrivateUse1, project_quantize);
  ops.impl("gdn_project_quantize", at::kMeta, project_quantize_meta);
}

extern "C" void run_chunk_io(void* stream, int rows, int requests, int64_t stride, int slots, int pitch, int xs, int ys,
                             float eps, bool finish, void** p);

namespace {
using ChunkInputs = std::tuple<Tensor, Tensor, Tensor>;
ChunkInputs prepare_meta(const Tensor& a, const Tensor&, const Tensor&, const Tensor&, const Tensor& state,
                         const Tensor& ids, const Tensor&) {
  std::array<int64_t, 3> shape = {1, a.size(0), 32};
  return {at::empty(shape, state.options()), at::empty(shape, a.options()),
          at::empty({ids.numel(), a2::gdn::Heads, a2::gdn::Dim, a2::gdn::Dim}, state.options())};
}

void submit_chunk(const Tensor& state, const Tensor& ids, const Tensor& x, const Tensor& y,
                  std::array<void*, 11> params, bool finish, float eps = 0) {
  check_state(state);
  auto slots = state.size(0), stride = state.stride(0), requests = ids.numel();
  auto rows = x.size(0), xs = x.stride(0), ys = y.stride(0), pitch = ids.stride(0);
  TORCH_CHECK(ids.dim() == 1 && ids.device() == state.device() && ids.scalar_type() == at::kInt &&
                  state.scalar_type() == at::kFloat && rows > 0 && requests > 0 &&
                  rows + requests * a2::gdn::Heads <= a2::MaxBlocks,
              "Invalid chunk rows or state indices");
  for (auto t : {&x, &y})
    TORCH_CHECK(t->device() == state.device() && t->scalar_type() == at::kBFloat16 && t->stride(-1) == 1,
                "Expected BF16 chunk features");
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand::RunOpApiV2(finish ? "GdnChunkFinish" : "GdnChunkPrepare", [=]() mutable -> int {
    run_chunk_io(stream, rows, requests, stride, slots, pitch, xs, ys, eps, finish, params.data());
    return 0;
  });
}

ChunkInputs prepare_chunk(const Tensor& a, const Tensor& b, const Tensor& log, const Tensor& dt, const Tensor& state,
                          const Tensor& ids, const Tensor& init) {
  TORCH_CHECK(a.dim() == 2 && a.size(1) == a2::gdn::Heads && b.sizes() == a.sizes() && init.sizes() == ids.sizes() &&
                  init.device() == state.device() && init.is_contiguous() && init.scalar_type() == at::kBool,
              "Invalid GDN prefill gates or initialization mask");
  for (auto t : {&log, &dt})
    TORCH_CHECK(t->numel() == a2::gdn::Heads && t->is_contiguous() && t->device() == state.device() &&
                    t->scalar_type() == at::kFloat,
                "Expected FP32 per-head gate parameters");
  auto [g, beta, packed] = prepare_meta(a, b, log, dt, state, ids, init);
  submit_chunk(state, ids, a, b,
               {state.data_ptr(), packed.data_ptr(), ids.data_ptr(), init.data_ptr(), a.data_ptr(), b.data_ptr(),
                log.data_ptr(), dt.data_ptr(), nullptr, g.data_ptr(), beta.data_ptr()},
               false);
  return {g, beta, packed};
}

void finish_chunk(const Tensor& state, const Tensor& ids, const Tensor& packed, const Tensor& x, const Tensor& z,
                  const Tensor& gamma, double eps, const Tensor& out) {
  TORCH_CHECK(packed.sizes() == at::IntArrayRef({ids.numel(), a2::gdn::Heads, a2::gdn::Dim, a2::gdn::Dim}) &&
                  packed.is_contiguous() && packed.device() == state.device() && packed.scalar_type() == at::kFloat &&
                  x.sizes() == at::IntArrayRef({x.size(0), a2::gdn::Heads, a2::gdn::Dim}) && z.sizes() == x.sizes() &&
                  x.stride(1) == a2::gdn::Dim && z.stride(1) == a2::gdn::Dim && gamma.numel() == a2::gdn::Dim &&
                  out.sizes() == x.sizes() && eps > 0,
              "Invalid GDN prefill output or state");
  for (auto t : {&out, &gamma})
    TORCH_CHECK(t->is_contiguous() && t->device() == state.device() && t->scalar_type() == at::kBFloat16,
                "Expected contiguous BF16 chunk output and weight");
  submit_chunk(state, ids, x, z,
               {state.data_ptr(), packed.data_ptr(), ids.data_ptr(), nullptr, x.data_ptr(), z.data_ptr(), nullptr,
                nullptr, gamma.data_ptr(), nullptr, out.data_ptr()},
               true, eps);
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def(
      "gdn_chunk_prepare(Tensor a, Tensor b, Tensor log, Tensor dt, Tensor state, Tensor ids, Tensor init) -> "
      "(Tensor, Tensor, Tensor)");
  ops.impl("gdn_chunk_prepare", at::kPrivateUse1, prepare_chunk);
  ops.impl("gdn_chunk_prepare", at::kMeta, prepare_meta);
  ops.def(
      "gdn_chunk_finish(Tensor(a!) state, Tensor ids, Tensor packed, Tensor x, Tensor z, Tensor weight, "
      "float eps, Tensor(b!) out) -> ()");
  ops.impl("gdn_chunk_finish", at::kPrivateUse1, finish_chunk);
  ops.impl("gdn_chunk_finish", at::kMeta,
           [](const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, double,
              const Tensor&) {});
}
