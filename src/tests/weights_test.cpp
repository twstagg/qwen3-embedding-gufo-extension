// Host-only test for weight artifact selection (no GPU, no model files).
//
// Exercises the same selector Engine::Impl::LoadWeights uses
// (SelectWeightArtifact in src/probe.cpp): a directory holding both
// `model.safetensors` and a `.gguf` file must fail with an error naming both
// files and stating which to remove, and a GGUF-only directory must report
// the quantized (gguf) format. The BF16-only, multi-GGUF and empty cases pin
// the surrounding behavior so the guard cannot silently re-scope it.
#include "src/probe.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace gufo::models::qwen3_embedding;

namespace fs = std::filesystem;
namespace {

int failures = 0;
void Expect(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok)
    ++failures;
}
void Write(const fs::path& p, const std::string& s) {
  std::ofstream(p, std::ios::binary) << s;
}

bool Contains(const std::string& hay, const std::string& needle) {
  return hay.find(needle) != std::string::npos;
}

}  // namespace

int main() {
  const fs::path base =
      fs::temp_directory_path() /
      ("qwen3_embedding_weights_test_" + std::to_string(std::rand()));
  fs::create_directories(base);

  // Mixed directory: both artifacts present. Must fail, naming both files
  // and stating which to remove.
  {
    const fs::path d = base / "mixed";
    fs::create_directories(d);
    Write(d / "model.safetensors", "x");
    Write(d / "Qwen3-Embedding-0.6B-Q8_0.gguf", "x");
    WeightSelection sel;
    std::string err;
    const bool ok = SelectWeightArtifact(d.string(), &sel, &err);
    Expect(!ok, "mixed directory fails to load");
    if (!ok) {
      Expect(Contains(err, "model.safetensors"),
             "mixed error names model.safetensors");
      Expect(Contains(err, ".gguf"), "mixed error names the .gguf file");
      Expect(Contains(err, "Qwen3-Embedding-0.6B-Q8_0.gguf"),
             "mixed error names the gguf filename");
      Expect(Contains(err, "remove"),
             "mixed error states which file to remove");
      Expect(Contains(err, "ambiguous weights"),
             "mixed error uses the ambiguous-weights precedent");
      std::printf("info  mixed error: %s\n", err.c_str());
    } else {
      Expect(false, "mixed directory must not select an artifact");
    }
  }

  // GGUF-only directory: must succeed and report the quantized format.
  {
    const fs::path d = base / "gguf-only";
    fs::create_directories(d);
    Write(d / "Qwen3-Embedding-0.6B-Q8_0.gguf", "x");
    WeightSelection sel;
    std::string err;
    const bool ok = SelectWeightArtifact(d.string(), &sel, &err);
    Expect(ok, "gguf-only directory loads");
    if (ok) {
      Expect(sel.kind == WeightKind::kGguf,
             "gguf-only directory reports the quantized format");
      Expect(WeightKindName(sel.kind) == "gguf",
             "quantized format name is gguf");
      Expect(Contains(sel.path, ".gguf"),
             "gguf-only selection points at the .gguf file");
      Expect(Contains(sel.path, "Qwen3-Embedding-0.6B-Q8_0.gguf"),
             "gguf-only selection names the gguf filename");
    }
  }

  // BF16-only directory: must succeed and report bf16.
  {
    const fs::path d = base / "bf16-only";
    fs::create_directories(d);
    Write(d / "model.safetensors", "x");
    WeightSelection sel;
    std::string err;
    const bool ok = SelectWeightArtifact(d.string(), &sel, &err);
    Expect(ok, "bf16-only directory loads");
    if (ok) {
      Expect(sel.kind == WeightKind::kBf16,
             "bf16-only directory reports bf16");
      Expect(WeightKindName(sel.kind) == "bf16",
             "bf16 format name is bf16");
      Expect(Contains(sel.path, "model.safetensors"),
             "bf16 selection points at model.safetensors");
    }
  }

  // Multi-GGUF precedent: still a hard error telling the operator to keep
  // one file.
  {
    const fs::path d = base / "multi-gguf";
    fs::create_directories(d);
    Write(d / "a.gguf", "x");
    Write(d / "b.gguf", "x");
    WeightSelection sel;
    std::string err;
    const bool ok = SelectWeightArtifact(d.string(), &sel, &err);
    Expect(!ok, "multi-gguf directory fails to load");
    if (!ok) {
      Expect(Contains(err, "keep one .gguf file"),
             "multi-gguf error keeps the precedent wording");
    }
  }

  // Empty directory: no weights.
  {
    const fs::path d = base / "empty";
    fs::create_directories(d);
    WeightSelection sel;
    std::string err;
    const bool ok = SelectWeightArtifact(d.string(), &sel, &err);
    Expect(!ok, "empty directory fails to load");
    if (!ok) {
      Expect(Contains(err, "no weights"),
             "empty error reports no weights");
    }
  }

  fs::remove_all(base);
  std::printf("RESULT qwen3_embedding_weights_test %s\n",
              failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
