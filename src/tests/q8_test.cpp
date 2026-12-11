// Host-only test for the Q8_0-packed weight path (no GPU, no model files).
//
// Checks the packed format helpers in src/q8.hpp against gufo's own CPU
// oracle (gufo::quant::DequantizeQ8_0 / DotProductQ8_0, the same decode
// formula the device GEMM implements in-kernel): a host-quantized row must
// dequantize through the oracle to the manual d*q values, the dot product
// must match, and the packed geometry must be exactly the Q8 checkpoint
// layout (U8 [rows, cols/32*34]) the loader accepts.
#include <gufo/ext/experimental/ggml_dequant.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <vector>

#include "src/q8.hpp"

namespace qwen3_embedding = gufo::models::qwen3_embedding;
namespace q8 = qwen3_embedding::q8;

namespace {

int failures = 0;
void Expect(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok)
    ++failures;
}

bool Near(float a, float b, float eps = 1e-6F) {
  return std::fabs(a - b) <= eps;
}

}  // namespace

int main() {
  // fp16 bit conversions: exact reference values.
  Expect(q8::Fp32ToFp16Bits(1.0F) == 0x3C00, "1.0f encodes as fp16 0x3C00");
  Expect(q8::Fp32ToFp16Bits(-2.0F) == 0xC000, "-2.0f encodes as fp16 0xC000");
  Expect(Near(q8::Fp16BitsToFp32(0x3C00), 1.0F), "fp16 0x3C00 decodes to 1.0f");
  Expect(Near(q8::Fp16BitsToFp32(0xC000), -2.0F),
         "fp16 0xC000 decodes to -2.0f");

  // Packed geometry: the exact widths the loader accepts.
  Expect(q8::PackedRowBytes(1024) == 1088, "K=1024 packs to 1088 bytes/row");
  Expect(q8::PackedRowBytes(2048) == 2176, "K=2048 packs to 2176 bytes/row");
  Expect(q8::PackedRowBytes(3072) == 3264, "K=3072 packs to 3264 bytes/row");
  Expect(q8::IsPackedShape({2048, 1088}, 2048, 1024),
         "q_proj packed shape accepted");
  Expect(q8::IsPackedShape({1024, 3264}, 1024, 3072),
         "down_proj packed shape accepted");
  Expect(!q8::IsPackedShape({2048, 1024}, 2048, 1024),
         "dense shape is not a packed shape");
  Expect(!q8::IsPackedShape({2048, 1087}, 2048, 1024),
         "short packed row rejected");
  Expect(sizeof(::gufo::quant::block_q8_0) == 34,
         "gufo block_q8_0 is 34 bytes");

  // Quantize one block with a known answer, then check gufo's oracle
  // decodes our bytes to the manual d*q values.
  alignas(4) float row[32];
  for (int i = 0; i < 32; ++i)
    row[i] = (i - 16) * 0.25F;  // amax = 4.0, d = 4/127
  std::uint8_t packed[q8::kBlockBytes];
  q8::QuantizeRowQ8_0(row, packed, 32);
  const float d = q8::Fp16BitsToFp32(
      static_cast<std::uint16_t>(packed[0] | (packed[1] << 8)));
  Expect(Near(d, 4.0F / 127.0F, 2e-6F), "block scale is amax/127 in fp16");
  float oracle[32];
  ::gufo::quant::DequantizeQ8_0(packed, oracle, 32);
  bool decode_ok = true;
  for (int i = 0; i < 32; ++i) {
    const float want =
        d * static_cast<float>(static_cast<std::int8_t>(packed[2 + i]));
    if (!Near(oracle[i], want, 1e-7F))
      decode_ok = false;
  }
  Expect(decode_ok, "gufo DequantizeQ8_0 matches manual d*q on our packing");
  bool codes_ok = true;
  for (int i = 0; i < 32; ++i) {
    const int want = static_cast<int>(std::round(row[i] / d));
    const int got = static_cast<std::int8_t>(packed[2 + i]);
    if (want != got)
      codes_ok = false;
  }
  Expect(codes_ok, "codes are round(x/d) clamped to [-127, 127]");

  // Oracle dot product against the manual dot over the same bytes.
  std::vector<float> x(32);
  for (int i = 0; i < 32; ++i)
    x[i] = (i % 7 - 3) * 0.125F;
  const float dot_oracle = ::gufo::quant::DotProductQ8_0(
      packed, std::span<const float>(x.data(), x.size()), 32);
  double dot_manual = 0.0;
  for (int i = 0; i < 32; ++i)
    dot_manual += static_cast<double>(oracle[i]) * x[i];
  Expect(Near(dot_oracle, static_cast<float>(dot_manual), 1e-5F),
         "gufo DotProductQ8_0 matches the manual dot");

  // All-zero block: scale zero, codes zero, oracle decodes exact zeros.
  float zeros[32] = {};
  std::uint8_t zpacked[q8::kBlockBytes];
  q8::QuantizeRowQ8_0(zeros, zpacked, 32);
  bool zero_ok = zpacked[0] == 0 && zpacked[1] == 0;
  for (int i = 0; i < 32; ++i)
    zero_ok = zero_ok && zpacked[2 + i] == 0;
  Expect(zero_ok, "zero block packs as zero scale and zero codes");
  float zdec[32];
  for (float& v : zdec)
    v = 99.0F;
  ::gufo::quant::DequantizeQ8_0(zpacked, zdec, 32);
  bool zdec_ok = true;
  for (float v : zdec)
    zdec_ok = zdec_ok && v == 0.0F;
  Expect(zdec_ok, "zero block dequantizes to exact zeros");

  // Multi-block row: each block carries its own scale.
  float two[64];
  for (int i = 0; i < 32; ++i) {
    two[i] = 0.5F;
    two[32 + i] = -64.0F + i;
  }
  std::uint8_t two_packed[2 * q8::kBlockBytes];
  q8::QuantizeRowQ8_0(two, two_packed, 64);
  float two_dec[64];
  ::gufo::quant::DequantizeQ8_0(two_packed, two_dec, 64);
  const float d0 = q8::Fp16BitsToFp32(
      static_cast<std::uint16_t>(two_packed[0] | (two_packed[1] << 8)));
  const float d1 = q8::Fp16BitsToFp32(static_cast<std::uint16_t>(
      two_packed[34] | (two_packed[35] << 8)));
  Expect(Near(d0, 0.5F / 127.0F, 1e-5F) && Near(d1, 64.0F / 127.0F, 5e-4F),
         "each 32-block carries its own scale");
  bool two_ok = true;
  for (int i = 0; i < 64; ++i) {
    const std::uint8_t* blk = two_packed + (i / 32) * q8::kBlockBytes;
    const float dd = (i < 32) ? d0 : d1;
    const float want =
        dd * static_cast<float>(static_cast<std::int8_t>(blk[2 + i % 32]));
    if (!Near(two_dec[i], want, 1e-6F))
      two_ok = false;
  }
  Expect(two_ok, "two-block row decodes block by block");

  std::printf("RESULT qwen3_embedding_q8_test %s\n",
              failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
