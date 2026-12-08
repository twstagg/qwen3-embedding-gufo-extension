// GPU test: engine vectors against the float32 sentence-transformers reference
// (docs/QUALITY.md).
//
//   qwen3_embedding_embedding_golden_test --model DIR
//
// CTest runs it as qwen3_embedding.embedding_golden with the model directory
// in GUFO_QWEN3_EMBEDDING_MODEL, and skips it (77) without one. The fixture
// (tests/fixtures/qwen3_embedding/embedding_golden.json) holds the four
// reference vectors with five significant digits per value; the reference
// script is tools/models/qwen3_embedding/reference_embeddings.py.
//
// The fixture stores each case as pieces: the `prompt_name` reply from the
// `prompts` table plus the raw `input`. The test encodes each non-empty
// piece on its own and concatenates the id streams, exactly the route the
// server runner takes, then appends the pooling EOS. Encoding the
// pre-concatenated prompt+input string as one piece is NOT equivalent: BPE
// merges across the boundary on "Query:Explain gravity" (21 vs 22 tokens)
// and drops that query to 0.9916 cosine against the reference, so callers
// must send the raw input with `prompt_name`, never pre-concatenated text.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/engine.hpp"

#ifndef GUFO_QWEN3_EMBEDDING_GOLDEN
#define GUFO_QWEN3_EMBEDDING_GOLDEN \
  "tests/fixtures/qwen3_embedding/embedding_golden.json"
#endif

namespace qwen3_embedding = gufo::models::qwen3_embedding;

namespace {

std::string FixturePath(const std::string& compiled) {
  if (!std::filesystem::exists(compiled)) {
    if (const char* dir = std::getenv("GUFO_FIXTURE_DIR")) {
      return (std::filesystem::path(dir) /
              std::filesystem::path(compiled).filename())
          .string();
    }
  }
  return compiled;
}

void Fail(const std::string& msg) {
  std::fprintf(stderr, "FAIL qwen3_embedding_embedding_golden_test: %s\n",
               msg.c_str());
  std::exit(1);
}

void Check(bool ok, const std::string& what) {
  if (!ok)
    Fail(what);
}

double Cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return dot / std::sqrt(na * nb);
}

std::string Slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// The golden gate in QUALITY.md, matching the embeddinggemma-2 bound.
constexpr double kMinimumCosine = 0.9999;

}  // namespace

int main(int argc, char** argv) {
  const char* configured = std::getenv("GUFO_QWEN3_EMBEDDING_MODEL");
  const std::filesystem::path model_root =
      argc > 1 ? argv[1]
               : (configured != nullptr ? configured
                                        : "models/qwen3-embedding-0.6b");
  if (!std::filesystem::exists(model_root / "model.safetensors")) {
    std::fprintf(stderr,
                 "SKIP qwen3_embedding_embedding_golden_test: external model "
                 "unavailable\n");
    return 77;
  }

  std::string err;
  auto engine = qwen3_embedding::Engine::Create(
      model_root.string(), qwen3_embedding::EngineOptions{}, &err);
  if (!engine) {
    std::fprintf(stderr, "SKIP qwen3_embedding_embedding_golden_test: %s\n",
                 err.c_str());
    return 77;
  }

  const std::string tok_json = Slurp((model_root / "tokenizer.json").string());
  Check(!tok_json.empty(), "tokenizer.json must be readable");
  auto tokenizer = gufo::tokenization::QwenTokenizer::CreateFromTokenizerJson(
      tok_json, static_cast<std::size_t>(engine->config().vocab), &err);
  Check(tokenizer != nullptr, "tokenizer.json: " + err);
  const auto eos_opt = tokenizer->FindSpecialToken("<|endoftext|>");
  Check(eos_opt.has_value(), "tokenizer.json is missing <|endoftext|>");
  const std::uint32_t eos = *eos_opt;

  std::ifstream input(FixturePath(GUFO_QWEN3_EMBEDDING_GOLDEN));
  Check(input.good(), "embedding fixture must be readable");
  std::ostringstream contents;
  contents << input.rdbuf();
  const gufo::json::Value fixture = gufo::json::parse(contents.str());
  const gufo::json::Value* cases = fixture.find("cases");
  Check(cases != nullptr && cases->is_array() && cases->size() > 0,
        "fixture must hold cases");

  const gufo::json::Value* prompts = fixture.find("prompts");
  Check(prompts != nullptr && prompts->is_object(),
        "fixture must hold the prompts table");
  std::vector<std::vector<std::int32_t>> seqs;
  std::vector<std::vector<float>> expected;
  std::vector<std::string> names;
  std::vector<std::size_t> ref_tokens;
  for (const auto& entry : cases->items()) {
    const std::string name = entry.member_str("name");
    const std::string input = entry.member_str("input");
    std::string prompt;
    const gufo::json::Value* prompt_name = entry.find("prompt_name");
    if (prompt_name != nullptr && !prompt_name->is_null()) {
      Check(prompt_name->is_string(),
            "prompt_name must be a string for " + name);
      const gufo::json::Value* table = prompts->find(prompt_name->str());
      Check(table != nullptr && table->is_string(),
            "fixture prompt must resolve for " + name);
      prompt = table->str();
    }
    std::vector<std::uint32_t> ids;
    for (const auto& id : entry.find("token_ids")->items())
      ids.push_back(static_cast<std::uint32_t>(id.as_double()));
    gufo::tokenization::TokenizerOptions opts;
    opts.add_bos = false;
    opts.add_eos = false;
    opts.parse_special_tokens = false;
    std::vector<std::uint32_t> got;
    if (!prompt.empty()) {
      const auto before = tokenizer->Encode(prompt, opts);
      got.insert(got.end(), before.begin(), before.end());
    }
    if (!input.empty()) {
      const auto after = tokenizer->Encode(input, opts);
      got.insert(got.end(), after.begin(), after.end());
    }
    Check(got == ids,
          "token ids must match the reference pieces route for " + name);
    std::vector<std::int32_t> seq;
    seq.reserve(got.size() + 1);
    for (const auto id : got)
      seq.push_back(static_cast<std::int32_t>(id));
    seq.push_back(static_cast<std::int32_t>(eos));
    seqs.push_back(std::move(seq));
    std::vector<float> vec;
    for (const auto& v : entry.find("embedding")->items())
      vec.push_back(static_cast<float>(v.as_double()));
    Check(vec.size() == 1024, "reference width");
    expected.push_back(std::move(vec));
    names.push_back(name);
    ref_tokens.push_back(ids.size());
  }

  std::vector<std::vector<float>> actual;
  const auto st = engine->Embed(seqs, nullptr, &actual, &err);
  Check(st == qwen3_embedding::Status::kOk, "Embed: " + err);
  Check(actual.size() == expected.size(), "one embedding per case");

  double worst = 1.0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double c = Cosine(actual[i], expected[i]);
    worst = std::min(worst, c);
    std::printf("%s (%zu ref tokens, %zu with EOS): cosine %.6f\n",
                names[i].c_str(), ref_tokens[i], seqs[i].size(), c);
    Check(c >= kMinimumCosine,
          "embedding differs from the reference for " + names[i]);
  }
  std::printf("worst cosine %.6f (gate >= %.4f)\n", worst, kMinimumCosine);
  std::printf("PASS qwen3_embedding_embedding_golden_test\n");
  return 0;
}
