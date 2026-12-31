// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"
#include "../common/include/kernel/a2_decode.h"

// Per-token A8 conversion shared by activation and expert projections.
// Scratch occupies [32, 84) KiB in UB. Keep the FP32 row below it.
namespace a2_quant {
using FU = __ubuf__ float*;
using HU = __ubuf__ half*;
using BU = __ubuf__ bfloat16_t*;
using IU = __ubuf__ int8_t*;
using SU = __ubuf__ int16_t*;
using I4U = __ubuf__ int4b_t*;

// Input and SwiGLU producers own the first 32 KiB. The high and low
// INT4 planes stay live until MTE3 has copied both of them.
struct PackScratch {
  float magnitude[2304];
  float partial[256];
  float peak[512];
  half rounded[2560];
  int8_t bytes[3072];
  int8_t packed[12288];
  half upper[4096];
  int16_t mask[4096];
  int8_t lower[4096];
};
constexpr int InputBytes = 32 * 1024;
static_assert(InputBytes + sizeof(PackScratch) <= a2::Hardware::ubSize);
__aicore__ inline __ubuf__ PackScratch* pack_scratch() { return (__ubuf__ PackScratch*)InputBytes; }

__aicore__ inline void vb() { pipe_barrier(PIPE_V); }
__aicore__ inline void begin_vec() {
  set_vector_mask(~0ULL, ~0ULL);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
__aicore__ inline void end_vec() {
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}
// x = 16 * floor(x / 16) + ((x & 15) - 8) + 8.
// The per-channel bias carried by the checkpoint restores the +8 term.
template <int K>
__aicore__ inline void encode8(IU x, IU out) {
  constexpr int r = K / 128;
  auto buf = pack_scratch();
  HU a = buf->upper;
  SU mask = buf->mask;
  IU lo = buf->lower;
  I4U hi4 = (I4U)out, lo4 = (I4U)(out + K / 2);
  vconv_s82f16(a, x, r, 1, 1, 8, 4);
  vector_dup(mask, (int16_t)0x0f0f, r / 2, 1, 1, 8, 0);
  vb();
  vmuls(a, a, (half)0.0625, r, 1, 1, 8, 8);
  vand((__ubuf__ uint16_t*)lo, (__ubuf__ uint16_t*)x, (__ubuf__ uint16_t*)mask, r / 2, 1, 1, 1, 8, 8, 8);
  vb();
  vconv_f162s4f(hi4, a, r, 1, 1, 2, 8);
  vb();
  vconv_s82f16(a, lo, r, 1, 1, 8, 4);
  vb();
  vadds(a, a, (half)-8.0, r, 1, 1, 8, 8);
  vb();
  vconv_f162s4(lo4, a, r, 1, 1, 2, 8);
}

// One 64-lane reduction for each 64 elements, then a masked reduction
// of the partial maxima. The caller decides how to apply the row scale.
__aicore__ inline void row_max(FU data, FU mag, FU partial, FU peak, int repeats) {
  vabs(mag, data, repeats, 1, 1, 8, 8);
  vb();
  vcmax(partial, mag, repeats, 1, 1, 8, Order_t::ONLY_VALUE);
  vb();
  set_vector_mask(0, ~0ULL >> (64 - repeats));
  vcmax(peak, partial, 1, 1, 1, 8, Order_t::ONLY_VALUE);
  set_vector_mask(~0ULL, ~0ULL);
}

template <bool RoundInput>
__aicore__ inline void cast_int8(FU data, FU scratch, HU temp, IU out, int repeats) {
  if constexpr (RoundInput) {
    auto rounded = (__ubuf__ int32_t*)scratch;
    vconv_f322s32r(rounded, data, repeats, 1, 1, 8, 8);
    vb();
    vconv_s322f32(data, rounded, repeats, 1, 1, 8, 8);
    vb();
  }
  vconv_f322f16r(temp, data, repeats, 1, 1, 4, 8);
  vb();
  vconv_f162s8r(out, temp, repeats / 2, 1, 1, 4, 8);
  vb();
}

template <int K, bool Input, bool Split = true, bool Broadcast = Split>
__aicore__ inline void pack_row(FU data, __gm__ int8_t* output, __gm__ float* scales) {
  auto buf = pack_scratch();
  FU mag = buf->magnitude, m = buf->partial, r = buf->peak;
  HU fh = buf->rounded;
  IU x = buf->bytes, packed = buf->packed;
  row_max(data, mag, m, r, K / 64);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  float q = r[0] / 127.f;

  float inv = q > 0.f ? 1.f / q : 0.f;
  // Repeat the scale across the existing 32-byte slot for vector broadcast.
  vector_dup(r, q, 1, 1, 1, 8, 0);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  if constexpr (Broadcast)
    copy_ubuf_to_gm(scales, r, 0, 1, 1, 0, 0);
  else
    copy_ubuf_to_gm_align_b32(scales, r, 0, 1, sizeof(float), 0, 0, 0, 0);
  if constexpr (Input) {
    float divisor = q > 0.f ? q : 1.0f;
    vector_dup(mag, divisor, 1, 1, 1, 8, 0);
    vb();
    vdiv(data, data, mag, K / 64, 1, 1, 1, 8, 8, 0);
    vb();
  } else {
    vmuls(data, data, inv, K / 64, 1, 1, 8, 8);
    vb();
  }
  cast_int8<Input>(data, mag, fh, x, K / 64);
  if constexpr (Split) encode8<K>(x, packed);
  end_vec();
  copy_ubuf_to_gm(output, Split ? packed : x, 0, 1, K / 32, 0, 0);
}
}  // namespace a2_quant
