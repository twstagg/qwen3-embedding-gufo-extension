// Q8_0 block geometry and host-side format conversions for the
// Qwen3-Embedding extension (host and device; this header is included from
// both the host loader/tests and the HIP kernels, so the decode below must
// stay portable).
//
// Q8 weights arrive only through the official GGUF artifact
// (Qwen/Qwen3-Embedding-0.6B-GGUF): each packed row holds, per 32-element
// logical block in K order, the GGML block_q8_0 bytes (one fp16-LE scale d
// followed by 32 int8 codes, stored value fp32(d) * qs). This is the same
// block layout and decode formula as gufo::quant::block_q8_0 and the CPU
// DequantizeQ8_0 oracle (gufo/ext/experimental/ggml_dequant.hpp), and the
// same packing llama.cpp uses for Q8_0; the device GEMM decodes it in-kernel
// with the same arithmetic (see src/hip/rr_gemm.hpp), so the weights stay
// packed in device memory. All linear K here (1024/2048/3072) are multiples
// of 32.
//
// The scale is fp16, not bf16: their exponents overlap in the top bits, so
// reading d as bf16 does not merely lose precision, it collapses true
// scales of order 1e-4 to 1e-2 toward 1e-27, every linear underflows to
// exactly zero, and the model returns the same constant vector for every
// input. The shared Q8ScaleToFp32/Q8DequantValue below are the single
// source of truth for that decode: the device kernels call them, and the
// host test checks them against the oracle, so a wrong scale type fails the
// test.
//
// The GGUF file stores norms as F32 and (for the f16 artifact) linears as
// F16; the device holds BF16. F32ToBf16Bits converts them on the host at
// load with round-to-nearest-even. There is no bespoke packed-safetensors
// container and no converter: BF16 loads from the official
// model.safetensors, Q8_0 and F16 load from the official .gguf files.
#pragma once

#include <gufo/ext/experimental/ggml_dequant.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// The shared decode must be callable from device code (the GEMM staging
// and the embedding/head kernels) and from the host test. Plain inline
// compiles on the host; the HIP device pass needs the attributes.
#if defined(__HIP__) || defined(__CUDACC__)
#define GUFO_QWEN3_EMBEDDING_Q8_HD __host__ __device__
#else
#define GUFO_QWEN3_EMBEDDING_Q8_HD
#endif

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

// Exact fp16-bits -> fp32 without type punning, so it compiles for the
// device pass too. Every result is an exactly representable fp32 value
// produced by exact operations: (1 + mant/1024) needs 11 significant bits,
// the power of two scales exactly, and subnormals are mant * 2^-24. The
// host test checks this against Fp16BitsToFp32 over all 65536 patterns.
[[nodiscard]] GUFO_QWEN3_EMBEDDING_Q8_HD inline float Q8ScaleToFp32(
    std::uint16_t h) {
  const std::uint32_t u = h;
  const float sign = (u & 0x8000U) ? -1.0F : 1.0F;
  const std::uint32_t exp = (u >> 10) & 0x1FU;
  const std::uint32_t mant = u & 0x03FFU;
  if (exp == 0U)
    return sign * static_cast<float>(mant) * 5.960464477539063e-08F;
  if (exp == 0x1FU) {
    // Matches Fp16BitsToFp32, which folds every all-exponent pattern,
    // NaN payloads included, to infinity. Scales never land here.
    return sign * __builtin_huge_valf();
  }
  const float m = 1.0F + static_cast<float>(mant) * 0.0009765625F;
  const int e = static_cast<int>(exp) - 15;
  const float scale = e >= 0 ? static_cast<float>(1U << e)
                             : 1.0F / static_cast<float>(1U << -e);
  return sign * m * scale;
}

// The block_q8_0 element value both the device kernels and the host test
// decode: fp32(d) * qs[i], d read as fp16. Reading d as bf16 instead does
// not cost a little precision; it zeroes every weight (see above).
[[nodiscard]] GUFO_QWEN3_EMBEDDING_Q8_HD inline float Q8DequantValue(
    std::uint16_t d_bits, std::int8_t q) {
  return Q8ScaleToFp32(d_bits) * static_cast<float>(q);
}

// Portable fp32 -> bf16 bits, round-to-nearest-even. Converts the GGUF
// artifact's F32 norms (and, via Fp16BitsToFp32, its F16 weights) to the
// device's BF16 at load. Inf maps to Inf, NaN to a quiet NaN.
[[nodiscard]] inline std::uint16_t F32ToBf16Bits(float f) {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const std::uint32_t sign = u & 0x80000000U;
  if ((u & 0x7F800000U) == 0x7F800000U) {
    if ((u & 0x007FFFFFU) == 0)
      return static_cast<std::uint16_t>((sign >> 16) | 0x7F80U);
    return static_cast<std::uint16_t>((sign >> 16) | 0x7FC0U);
  }
  const std::uint32_t lsb = (u >> 16) & 1U;
  return static_cast<std::uint16_t>((u + 0x7FFFU + lsb) >> 16);
}

}  // namespace gufo::models::qwen3_embedding::q8
