// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "../cube_grid.h"

extern "C" void narrow_projection(void* stream, int m, int k, int n, bool fp32, int cores, void* x, void* w, void* y);
extern "C" void run_int8_projection(void* stream, int m, int k, int n, int cores, void** p);
extern "C" void run_quantize_rows(void* stream, int m, int k, void* x, void* out, void* scales);
namespace {
using Tensor = at::Tensor;

std::tuple<Tensor, Tensor> quantize_meta(const Tensor& x) {
  return {at::empty_symint(x.sym_sizes(), x.options().dtype(at::kChar)),
          at::empty_symint({x.sym_size(0)}, x.options().dtype(at::kFloat))};
}

std::tuple<Tensor, Tensor> quantize_rows(const Tensor& x) {
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16, "Expected BF16 activation rows");
  const auto m = x.size(0), k = x.size(1);
  if (m == 0 || m > a2::vector_count(x) || k == 0 || k % 128 || k > a2::RowChannels || !x.is_contiguous() ||
      at_npu::native::custom_ops::get_npu_format(x) != ACL_FORMAT_ND)
    return at_npu::native::custom_ops::npu_dynamic_quant(x);

  auto result = quantize_meta(x);
  auto stream = c10_npu::getCurrentNPUStream().stream();
  auto xp = x.data_ptr(), yp = std::get<0>(result).data_ptr(), sp = std::get<1>(result).data_ptr();
  at_npu::native::OpCommand::RunOpApiV2("QuantizeRows", [=]() -> int {
    run_quantize_rows(stream, m, k, xp, yp, sp);
    return 0;
  });
  return result;
}

Tensor projection_meta(const Tensor& x, const Tensor& w, bool fp32) {
  return at::empty_symint({x.sym_size(0), w.sym_size(0)}, x.options().dtype(fp32 ? at::kFloat : at::kBFloat16));
}
Tensor projection(const Tensor& x, const Tensor& w, bool fp32) {
  const auto m = x.size(0), k = x.size(1), n = w.size(0);
  using at_npu::native::custom_ops::get_npu_format;
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && w.size(1) == k && x.scalar_type() == at::kBFloat16 &&
                  w.scalar_type() == at::kBFloat16 && x.device() == w.device(),
              "Expected BF16 rows and weights on the same device");
  const auto available = a2::cube_count(x);
  const auto cores = m > 64 ? ((m + 63) / 64) * ((n + 31) / 32) : std::min<int64_t>(available, n / 16);
  if (m == 0 || cores > available || k == 0 || k % 1024 || k > UINT16_MAX || n == 0 || n % 16 || n > INT_MAX ||
      !x.is_contiguous() || w.stride(0) != 1 || w.stride(1) != n || get_npu_format(x) != ACL_FORMAT_ND ||
      get_npu_format(w) != ACL_FORMAT_FRACTAL_NZ) {
    return fp32 ? at::mm(x, w.t(), at::kFloat) : at::linear(x, w);
  }
  auto out = projection_meta(x, w, fp32);
  auto stream = c10_npu::getCurrentNPUStream().stream();
  auto xp = x.data_ptr(), wp = w.data_ptr(), yp = out.data_ptr();
  at_npu::native::OpCommand::RunOpApiV2("NarrowProjection", [=]() -> int {
    narrow_projection(stream, m, k, n, fp32, cores, xp, wp, yp);
    return 0;
  });
  return out;
}

Tensor int8_projection(const Tensor& x, const Tensor& w, const Tensor& ws, const std::optional<Tensor>& xs,
                       bool shared) {
  const auto m = x.size(0), k = x.size(1), n = w.size(1);
  using at_npu::native::custom_ops::get_npu_format;
  const auto scale_tiles = m * ((n + a2::ScaleColumns - 1) / a2::ScaleColumns);
  const bool resident = m <= 64 || ((m + 15) / 16 * 16) * k <= a2::Hardware::l0ASize;
  const bool supported = x.dim() == 2 && w.sizes() == at::IntArrayRef({k, n}) && w.device() == x.device() &&
                         x.scalar_type() == at::kChar && w.scalar_type() == at::kChar && x.is_contiguous() &&
                         w.is_contiguous() && k > 0 && k <= a2::RowChannels && k % 512 == 0 && m > 0 && resident &&
                         n > 0 && n % 64 == 0 && n <= 65536 && ws.numel() == n && ws.scalar_type() == at::kBFloat16 &&
                         ws.device() == x.device() && ws.is_contiguous() &&
                         (!xs || (xs->device() == x.device() && xs->numel() == m && xs->is_contiguous() &&
                                  xs->scalar_type() == at::kFloat && scale_tiles <= 2 * a2::vector_count(x))) &&
                         get_npu_format(x) == ACL_FORMAT_ND && get_npu_format(w) == ACL_FORMAT_FRACTAL_NZ;
  if (!supported) {
    const auto dtype = xs ? at::kBFloat16 : at::kInt;
    return at_npu::native::custom_ops::npu_quant_matmul(x, w, ws, {}, xs, {}, static_cast<int64_t>(dtype));
  }
  auto cores = a2::cube_count(x);
  if (shared) cores = a2::shared_expert_cores(cores, m);
  auto accum = at::empty({m, n}, x.options().dtype(at::kInt));
  auto y = xs ? at::empty({m, n}, x.options().dtype(at::kBFloat16)) : accum;
  auto stream = c10_npu::getCurrentNPUStream().stream();
  std::array<void*, 6> params = {
      x.data_ptr(), w.data_ptr(), accum.data_ptr(), ws.data_ptr(), xs ? xs->data_ptr() : nullptr, y.data_ptr()};
  at_npu::native::OpCommand::RunOpApiV2("Int8Projection", [=]() mutable -> int {
    run_int8_projection(stream, m, k, n, cores, params.data());
    return 0;
  });
  return y;
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("quantize_rows(Tensor x) -> (Tensor, Tensor)");
  ops.impl("quantize_rows", at::kPrivateUse1, quantize_rows);
  ops.impl("quantize_rows", at::kMeta, quantize_meta);
  ops.def("narrow_projection(Tensor x, Tensor weight, bool fp32) -> Tensor");
  ops.impl("narrow_projection", at::kPrivateUse1, projection);
  ops.impl("narrow_projection", at::kMeta, projection_meta);
  ops.def("int8_projection(Tensor x, Tensor weight, Tensor ws, Tensor? xs, bool shared=False) -> Tensor");
  ops.impl("int8_projection", at::kPrivateUse1, int8_projection);
  ops.impl("int8_projection", at::kMeta,
           [](const Tensor& x, const Tensor& w, const Tensor&, const std::optional<Tensor>& xs, bool) {
             return at::empty_symint({x.sym_size(0), w.sym_size(1)}, x.options().dtype(xs ? at::kBFloat16 : at::kInt));
           });
}

extern "C" void run_hc_mix(void* stream, int m, int n, int stride, int cores, void** p);
namespace {
Tensor hc_mix(const Tensor& x, const Tensor& norm, const Tensor& weight) {
  const auto rows = x.size(0), width = weight.size(0), stride = x.stride(0);
  TORCH_CHECK(rows > 0 && rows <= 4 * 128 && width > 0 && width % 256 == 0 && width <= 4 * 65536 &&
                  weight.sizes() == at::IntArrayRef({width, 256}) && x.sizes() == at::IntArrayRef({rows, 256}) &&
                  x.stride(1) == 1 && stride <= INT_MAX / rows && norm.sizes() == at::IntArrayRef({rows, width}) &&
                  norm.is_contiguous() && weight.is_contiguous(),
              "Expected rank-256 rows and four aligned HC streams");
  for (auto t : {&x, &norm, &weight})
    TORCH_CHECK(t->device() == x.device() && t->scalar_type() == at::kBFloat16 &&
                    at_npu::native::custom_ops::get_npu_format(*t) == ACL_FORMAT_ND,
                "Expected ND BF16 HC inputs on one device");
  auto y = at::empty({rows, width / 4}, x.options());
  auto activated = at::empty({rows, 256}, x.options());
  auto gate = at::empty_like(norm);
  auto cores = std::min<int64_t>(a2::cube_count(x), width / 64);
  auto stream = c10_npu::getCurrentNPUStream().stream();
  std::array<void*, 6> params = {x.data_ptr(), norm.data_ptr(),      weight.data_ptr(),
                                 y.data_ptr(), activated.data_ptr(), gate.data_ptr()};
  at_npu::native::OpCommand::RunOpApiV2("HcUpMix", [=]() mutable -> int {
    run_hc_mix(stream, rows, width / 4, stride, cores, params.data());
    return 0;
  });
  return y;
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("hc_up_mix(Tensor x, Tensor norm, Tensor weight) -> Tensor");
  ops.impl("hc_up_mix", at::kPrivateUse1, hc_mix);
  ops.impl("hc_up_mix", at::kMeta, [](const Tensor& x, const Tensor& norm, const Tensor&) {
    return at::empty_symint({x.sym_size(0), norm.sym_size(1) / 4}, x.options());
  });
}
