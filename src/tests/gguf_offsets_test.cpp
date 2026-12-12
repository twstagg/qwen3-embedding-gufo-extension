// Host-only test: gufo's GGUF reader against an independent parse of the
// official Q8_0 artifact.
//
// Opens Qwen3-Embedding-0.6B-Q8_0.gguf through gufo::core::GgufReader and
// checks every tensor against a hand-rolled GGUF header walk written here
// (no gufo code): dimensions, GGML type, byte count, and the absolute data
// offset honouring the data-section alignment padding. Sampled payload
// bytes are compared against the file itself, and real decoded values are
// asserted (a silent zero-fill must not pass): embedding scales nonzero
// and distinct across rows, norms finite and nonzero.
//
// Path from argv[1] or $GUFO_QWEN3_EMBEDDING_GGUF_Q8. Without the file the
// test skips (77), like the golden test without its model directory: the
// 639 MB artifact is pinned in models.lock.json but never vendored.
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/gguf_reader.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

namespace {

int failures = 0;
void Expect(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok)
    ++failures;
}

bool Near(float a, float b, float eps) {
  return std::fabs(a - b) <= eps;
}

struct Cursor {
  const char* p;
  std::size_t n;
  std::size_t off{0};
  bool ok{true};
  void Need(std::size_t k) {
    if (off + k > n)
      ok = false;
  }
  std::uint32_t U32() {
    Need(4);
    std::uint32_t v = 0;
    if (ok)
      std::memcpy(&v, p + off, 4);
    off += 4;
    return v;
  }
  std::uint64_t U64() {
    Need(8);
    std::uint64_t v = 0;
    if (ok)
      std::memcpy(&v, p + off, 8);
    off += 8;
    return v;
  }
  std::string Str() {
    const std::uint64_t ln = U64();
    Need(static_cast<std::size_t>(ln));
    std::string s;
    if (ok)
      s.assign(p + off, p + off + static_cast<std::size_t>(ln));
    off += static_cast<std::size_t>(ln);
    return s;
  }
};

struct TensorRef {
  std::string name;
  std::uint32_t type{0};
  std::vector<std::uint64_t> dims;
  std::uint64_t offset{0};
};

std::size_t EncodedSize(std::uint32_t type,
                        const std::vector<std::uint64_t>& dims) {
  std::uint64_t n = 1;
  for (auto d : dims)
    n *= d;
  if (type == 0)
    return static_cast<std::size_t>(n * 4);
  if (type == 1 || type == 30)
    return static_cast<std::size_t>(n * 2);
  if (type == 8)
    return static_cast<std::size_t>(n / 32 * 34);
  return 0;
}

// Reads [pos, pos+k) from the file.
std::vector<char> Pread(const std::string& path, std::uint64_t pos,
                         std::size_t k) {
  std::ifstream f(path, std::ios::binary);
  std::vector<char> out(k);
  f.seekg(static_cast<std::streamoff>(pos));
  f.read(out.data(), static_cast<std::streamsize>(k));
  if (!f || static_cast<std::size_t>(f.gcount()) != k)
    out.clear();
  return out;
}

float Fp16ToF32(std::uint16_t h) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000U) << 16;
  const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10) & 0x1FU;
  const std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x03FFU;
  std::uint32_t f = sign;
  if (exp == 0x1FU)
    f |= 0x7F800000U;
  else if (exp != 0)
    f |= (exp - 15 + 127) << 23 | (mant << 13);
  float out = 0.0F;
  std::memcpy(&out, &f, 4);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string path;
  if (argc > 1)
    path = argv[1];
  else if (const char* e = std::getenv("GUFO_QWEN3_EMBEDDING_GGUF_Q8"))
    path = e;
  if (path.empty()) {
    std::printf("SKIP qwen3_embedding_gguf_offsets_test: set "
                "GUFO_QWEN3_EMBEDDING_GGUF_Q8 to the official Q8_0 file\n");
    return 77;
  }
  {
    std::ifstream probe(path, std::ios::binary);
    if (!probe) {
      std::printf("SKIP qwen3_embedding_gguf_offsets_test: cannot read %s\n",
                  path.c_str());
      return 77;
    }
  }

  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(path, &err);
  Expect(reader != nullptr, "official Q8_0 GGUF opens through gufo reader");
  if (!reader) {
    std::printf("open error: %s\n", err.c_str());
    std::printf("RESULT qwen3_embedding_gguf_offsets_test %s\n",
                failures ? "FAIL" : "PASS");
    return 1;
  }

  // Independent header walk: 8 MB covers the ~5.9 MB header.
  const std::vector<char> head = Pread(path, 0, 8 << 20);
  Expect(head.size() == 8 << 20, "header prefix reads");
  Cursor c{head.data(), head.size()};
  Expect(std::string(c.p, 4) == "GGUF", "magic is GGUF");
  c.off = 4;
  Expect(c.U32() == 3, "version is 3");
  const std::uint64_t n_tensors = c.U64(), n_kv = c.U64();
  Expect(n_tensors == reader->GetTensorCount(), "tensor count agrees");
  std::uint64_t alignment = 32;
  for (std::uint64_t i = 0; i < n_kv && c.ok; ++i) {
    const std::string key = c.Str();
    const std::uint32_t typ = c.U32();
    if (key == "general.alignment" && typ == 4) {
      alignment = c.U32();
      continue;
    }
    if (typ == 8) {
      (void)c.Str();
    } else if (typ == 0 || typ == 1 || typ == 7) {
      c.off += 1;
    } else if (typ == 2 || typ == 3) {
      c.off += 2;
    } else if (typ == 4 || typ == 5 || typ == 6) {
      c.off += 4;
    } else if (typ == 10 || typ == 11 || typ == 12) {
      c.off += 8;
    } else if (typ == 9) {
      const std::uint32_t at = c.U32();
      const std::uint64_t ln = c.U64();
      if (at == 8) {
        for (std::uint64_t j = 0; j < ln; ++j)
          (void)c.Str();
      } else {
        static const std::size_t kSizes[13] = {1, 1, 2, 2, 4,
                                               4, 4, 1, 0, 0, 8, 8, 8};
        c.off += static_cast<std::size_t>(ln) * kSizes[at];
      }
    } else {
      c.ok = false;
    }
  }
  Expect(c.ok, "metadata walk parses");
  Expect(alignment == 32, "data alignment is 32");
  std::vector<TensorRef> refs;
  for (std::uint64_t i = 0; i < n_tensors && c.ok; ++i) {
    TensorRef t;
    t.name = c.Str();
    const std::uint32_t nd = c.U32();
    for (std::uint32_t j = 0; j < nd; ++j)
      t.dims.push_back(c.U64());
    t.type = c.U32();
    t.offset = c.U64();
    refs.push_back(std::move(t));
  }
  Expect(c.ok, "tensor info walk parses");
  Expect(refs.size() == 310, "file holds 310 tensors");
  const std::uint64_t header_end = c.off;
  const std::uint64_t data_start =
      (header_end + alignment - 1) / alignment * alignment;
  Expect(header_end == 5945533, "header ends where the reference says");
  Expect(data_start == 5945536, "3 alignment pad bytes honoured");
  const auto* base =
      static_cast<const char*>(reader->GetMappedRegions()[0].data);

  // Every tensor: dims, type, byte count and absolute offset agree, and the
  // reader's bytes match the file.
  bool layout_ok = true;
  // Order-independent: check each ref against the reader.
  for (const TensorRef& t : refs) {
    const gufo::core::GgufTensorInfo* info = reader->FindTensor(t.name);
    if (info == nullptr) {
      layout_ok = false;
      std::printf("missing in reader: %s\n", t.name.c_str());
      continue;
    }
    const std::size_t want_size = EncodedSize(t.type, t.dims);
    if (want_size == 0) {
      layout_ok = false;
      std::printf("unsized type in reference: %s\n", t.name.c_str());
      continue;
    }
    if (info->dimensions != t.dims ||
        static_cast<std::uint32_t>(info->type) != t.type ||
        info->size_bytes != want_size ||
        info->offset != t.offset ||
        info->data != base + (data_start + t.offset)) {
      layout_ok = false;
      std::printf("mismatch: %s\n", t.name.c_str());
    }
  }
  Expect(layout_ok, "all 310 reader offsets/sizes match the reference");
  Expect(reader->GetMappedRegions()[0].data == reader->GetData(),
         "mapped region base is the reader base");
  // Tiling: sorted file offsets must be contiguous from data_start.
  {
    std::vector<const TensorRef*> order;
    for (const auto& t : refs)
      order.push_back(&t);
    std::sort(order.begin(), order.end(),
              [](const TensorRef* a, const TensorRef* b) {
                return a->offset < b->offset;
              });
    bool tile_ok = true;
    std::uint64_t pos = data_start;
    for (const TensorRef* t : order) {
      if (data_start + t->offset != pos)
        tile_ok = false;
      pos = data_start + t->offset + EncodedSize(t->type, t->dims);
    }
    Expect(tile_ok, "tensors tile the data section with no gaps");
  }

  auto file_at = [&](std::uint64_t abs, std::size_t k) {
    return Pread(path, abs, k);
  };
  auto reader_of = [&](const char* name) {
    return reader->FindTensor(name);
  };

  // token_embd.weight: Q8_0 [1024, 151669] at file offset 4096.
  const auto* emb = reader_of("token_embd.weight");
  Expect(emb != nullptr, "token_embd.weight found");
  if (emb != nullptr) {
    Expect(emb->type == gufo::core::GgmlType::kQ8_0, "embed is Q8_0");
    Expect(emb->dimensions == std::vector<std::uint64_t>{1024, 151669},
           "embed dims are [1024, 151669]");
    Expect(emb->size_bytes == 151669u * 1088u, "embed is 165015872 bytes");
    Expect(emb->offset == 4096, "embed file offset is 4096");
    // First bytes through the reader match the file, and the scale is the
    // reference value (not zeros): d_bits 0x139f.
    const std::vector<char> f0 = file_at(data_start + 4096, 64);
    Expect(f0.size() == 64, "embed head bytes read from file");
    if (f0.size() == 64) {
      Expect(std::memcmp(f0.data(), emb->data, 64) == 0,
             "reader embed bytes match the file");
      const auto* b = static_cast<const unsigned char*>(emb->data);
      Expect(b[0] == 0x9F && b[1] == 0x13, "row 0 scale bits are 0x139f");
      const std::uint16_t d_bits =
          static_cast<std::uint16_t>(b[0] | (b[1] << 8));
      const float d = Fp16ToF32(d_bits);
      Expect(std::isfinite(d) && d > 1e-6F, "row 0 scale is sane fp16");
      // Exact fp16 value: a bf16 misread would give ~4e-27 instead.
      Expect(Near(d, 9.3030930e-04F, 1e-9F),
             "row 0 scale is exactly fp16(0x139f)");
      float dec[32];
      gufo::quant::DequantizeQ8_0(b, dec, 32);
      float mx = 0.0F;
      for (float v : dec)
        mx = std::fmax(mx, std::fabs(v));
      Expect(mx > 1e-6F, "row 0 decodes to nonzero values");
      // A mid-table row decodes sane and distinct from row 0.
      const auto* brow = static_cast<const unsigned char*>(emb->data) +
                         static_cast<std::size_t>(100000) * 1088;
      const std::vector<char> fr =
          file_at(data_start + 4096 + static_cast<std::uint64_t>(100000) * 1088,
                  34);
      Expect(fr.size() == 34, "mid-table row reads from file");
      if (fr.size() == 34) {
        Expect(std::memcmp(fr.data(), brow, 34) == 0,
               "reader mid-table row matches the file");
        Expect(brow[0] == 0xD0 && brow[1] == 0x0F,
               "row 100000 scale bits are 0x0fd0");
        Expect(Near(Fp16ToF32(static_cast<std::uint16_t>(brow[0] |
                                                        (brow[1] << 8))),
                    4.7683716e-04F, 1e-9F),
               "row 100000 scale is exactly fp16(0x0fd0)");
        Expect(std::memcmp(b, brow, 34) != 0,
               "rows 0 and 100000 differ");
      }
      // Row 1 differs from row 0 (no constant table).
      Expect(std::memcmp(b,
                         static_cast<const unsigned char*>(emb->data) + 1088,
                         1088) != 0,
             "rows 0 and 1 differ");
    }
  }

  // output_norm.weight: F32 [1024] at file offset 0, finite and nonzero.
  const auto* onorm = reader_of("output_norm.weight");
  Expect(onorm != nullptr, "output_norm.weight found");
  if (onorm != nullptr) {
    Expect(onorm->type == gufo::core::GgmlType::kF32, "final norm is F32");
    Expect(onorm->offset == 0, "final norm is the first tensor");
    const std::vector<char> f = file_at(data_start, 4096);
    Expect(f.size() == 4096, "norm bytes read from file");
    if (f.size() == 4096) {
      Expect(std::memcmp(f.data(), onorm->data, 4096) == 0,
             "reader norm bytes match the file");
      const float* v = static_cast<const float*>(onorm->data);
      bool finite = true, any_big = false, any_nz = false;
      for (int i = 0; i < 1024; ++i) {
        finite = finite && std::isfinite(v[i]);
        any_big = any_big || std::fabs(v[i]) > 1.0F;
        any_nz = any_nz || v[i] != 0.0F;
      }
      Expect(finite, "norm values are finite");
      Expect(any_nz, "norm is not all zeros");
      Expect(any_big, "norm has entries above 1.0");
    }
  }

  // A mid-network Q8 linear: blk.0.attn_q first block scale 0x0cb1, file
  // bytes match, decodes sane.
  const auto* q0 = reader_of("blk.0.attn_q.weight");
  Expect(q0 != nullptr, "blk.0.attn_q.weight found");
  if (q0 != nullptr) {
    Expect(q0->dimensions == std::vector<std::uint64_t>{1024, 2048},
           "attn_q dims are [1024, 2048]");
    const std::vector<char> f =
        file_at(data_start + q0->offset, 64);
    Expect(f.size() == 64, "attn_q head bytes read from file");
    if (f.size() == 64) {
      Expect(std::memcmp(f.data(), q0->data, 64) == 0,
             "reader attn_q bytes match the file");
      const auto* b = static_cast<const unsigned char*>(q0->data);
      Expect(b[0] == 0xB1 && b[1] == 0x0C,
             "attn_q block 0 scale bits are 0x0cb1");
      const float d = Fp16ToF32(
          static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
      Expect(std::isfinite(d) && d > 1e-6F, "attn_q scale is sane fp16");
      Expect(Near(d, 2.8634071e-04F, 1e-9F),
             "attn_q scale is exactly fp16(0x0cb1)");
    }
  }

  // Tail of the data section through the reader matches the file.
  {
    const std::uint64_t tail = data_start + 623173952;
    const std::vector<char> f = file_at(tail, 128);
    const auto* t = reader_of("blk.27.ffn_down.weight");
    Expect(t != nullptr && t->offset == 623173952,
           "blk.27.ffn_down offset is 623173952");
    if (t != nullptr && f.size() == 128) {
      Expect(std::memcmp(f.data(), t->data, 128) == 0,
             "reader tail bytes match the file");
    }
  }

  std::printf("RESULT qwen3_embedding_gguf_offsets_test %s\n",
              failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
