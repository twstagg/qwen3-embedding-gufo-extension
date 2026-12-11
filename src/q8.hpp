// Q8_0-packed safetensors layout for the Qwen3-Embedding extension (host
// only; no GPU code).
//
// A Q8 checkpoint is a model directory with the same tensor names as the
// official BF16 checkpoint, where the GEMM weights (the seven linear
// projections per layer) and optionally the token embedding are stored
// quantized instead of BF16:
//
//   linear:  dtype U8, shape [rows, (cols / 32) * 34]
//   embed:   dtype U8, shape [vocab, (hidden / 32) * 34]
//   norms:   dtype BF16, unchanged shapes (RMSNorm weights stay dense)
//
// Each packed row holds, per 32-element logical block in K order, the GGML
// block_q8_0 bytes: one fp16-LE scale d followed by 32 int8 codes, so the
// stored value of element i is fp32(d) * qs[i] with no offset. This is the
// same block layout and decode formula as gufo::quant::block_q8_0 and the CPU
// DequantizeQ8_0 oracle (gufo/ext/experimental/ggml_dequant.hpp), and the
// same packing llama.cpp uses for Q8_0; the device GEMM decodes it in-kernel
// with the same arithmetic (see src/hip/rr_gemm.hpp), so the weights stay
// packed in device memory. All linear K here (1024/2048/3072) are multiples
// of 32, matching the quantized route's block-alignment rule.
//
// tools/models/qwen3_embedding/quantize_q8.py produces this layout from the
// official BF16 checkpoint.
#pragma once

#include <gufo/ext/experimental/ggml_dequant.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace gufo::models::qwen3_embedding::q8 {

// Block geometry of the Q8_0 packing. Must match gufo::quant::block_q8_0,
// the layout the device decoder and the CPU oracle agree on.
inline constexpr std::size_t kBlockElems = 32;
inline constexpr std::size_t kBlockBytes = 34;
static_assert(sizeof(::gufo::quant::block_q8_0) == kBlockBytes,
              "q8 block layout must match gufo::quant::block_q8_0");

// Packed row width in bytes for `cols` logical elements. The caller must
// ensure cols % kBlockElems == 0 (every linear K of this model is).
[[nodiscard]] inline std::size_t PackedRowBytes(std::uint64_t cols) {
  return static_cast<std::size_t>(cols / kBlockElems) * kBlockBytes;
}

// True when a safetensors [rows?, packed?] shape is the Q8 packing of a
// [rows, cols] logical matrix.
[[nodiscard]] inline bool IsPackedShape(const std::vector<std::uint64_t>& shape,
                                        std::uint64_t rows,
                                        std::uint64_t cols) {
  return shape.size() == 2 && shape[0] == rows && cols % kBlockElems == 0 &&
         shape[1] == PackedRowBytes(cols);
}

// Portable fp32 -> fp16 bits, round-to-nearest-even. Scales are small
// positive normals; overflow pins to max finite, underflow flushes to zero.
[[nodiscard]] inline std::uint16_t Fp32ToFp16Bits(float f) {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const std::uint32_t sign = (u >> 16) & 0x8000U;
  int exp = static_cast<int>((u >> 23) & 0xFFU) - 127 + 15;
  const std::uint32_t mant = u & 0x7FFFFFU;
  if (exp >= 31)
    return static_cast<std::uint16_t>(sign | 0x7BFFU);
  if (exp <= 0)
    return static_cast<std::uint16_t>(sign);
  std::uint32_t m = mant >> 13;
  const std::uint32_t rest = mant & 0x1FFFU;
  if (rest > 0x1000U || (rest == 0x1000U && (m & 1U))) {
    if (++m == 0x400U) {
      m = 0;
      if (++exp >= 31)
        return static_cast<std::uint16_t>(sign | 0x7BFFU);
    }
  }
  return static_cast<std::uint16_t>(sign |
                                    (static_cast<std::uint32_t>(exp) << 10) |
                                    m);
}

// Exact fp16-bits -> fp32 (fp16 -> fp32 is always exact). Zero and infinity
// map to themselves; subnormals flush to zero (scales never land there).
[[nodiscard]] inline float Fp16BitsToFp32(std::uint16_t h) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000U) << 16;
  const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10) & 0x1FU;
  const std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x03FFU;
  std::uint32_t f = sign;
  if (exp == 0x1FU) {
    f |= 0x7F800000U;
  } else if (exp != 0) {
    f |= (exp - 15 + 127) << 23 | (mant << 13);
  }
  float out = 0.0F;
  std::memcpy(&out, &f, 4);
  return out;
}

// Host Q8_0 quantizer with GGML semantics: per 32-element block,
// d = max|x| / 127, q = clamp(round-half-away(x / d), -127, 127); an
// all-zero block encodes as d = 0, q = 0. Used by the host unit test to check
// the packed arithmetic against gufo's CPU oracle; the checkpoint converter
// (tools/) implements the same rule.
inline void QuantizeRowQ8_0(const float* src, void* dst, std::size_t cols) {
  auto* out = static_cast<std::uint8_t*>(dst);
  for (std::size_t b = 0; b < cols / kBlockElems; ++b) {
    const float* blk = src + b * kBlockElems;
    float amax = 0.0F;
    for (std::size_t i = 0; i < kBlockElems; ++i) {
      const float v = blk[i] < 0 ? -blk[i] : blk[i];
      if (v > amax)
        amax = v;
    }
    const float d = amax / 127.0F;
    const std::uint16_t hs =
        d == 0.0F ? 0 : Fp32ToFp16Bits(d);
    out[0] = static_cast<std::uint8_t>(hs & 0xFFU);
    out[1] = static_cast<std::uint8_t>(hs >> 8);
    const float df = Fp16BitsToFp32(hs);
    const float inv = df != 0.0F ? 1.0F / df : 0.0F;
    for (std::size_t i = 0; i < kBlockElems; ++i) {
      int qq = 0;
      if (df != 0.0F) {
        const float x = blk[i] * inv;
        qq = static_cast<int>(x + (x >= 0 ? 0.5F : -0.5F));
        if (qq > 127)
          qq = 127;
        if (qq < -127)
          qq = -127;
      }
      out[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qq));
    }
    out += kBlockBytes;
  }
}

}  // namespace gufo::models::qwen3_embedding::q8
