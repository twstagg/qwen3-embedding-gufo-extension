// Host-only (no GPU) probing of a model directory.
#pragma once

#include <map>
#include <string>
#include <string_view>

namespace gufo::models::qwen3_embedding {

// True when `model_root` is the official Qwen3-Embedding-0.6B checkpoint this
// model runs: the BF16 directory carries config.json naming Qwen3ForCausalLM
// with the 0.6B shape, tokenizer.json, weights as model.safetensors or one
// .gguf file, and structural embedding evidence (1_Pooling/config.json,
// config_sentence_transformers.json, modules.json pooling entry, README
// marker, or a Qwen embedding architecture); the quantized install set holds
// only the GGUF whose metadata carries the shape and embedding identity. The
// directory name is never evidence. A plain Qwen3 language model and the
// matching Qwen3-Reranker checkpoint are not claimed.
bool ProbeQwen3Embedding(std::string_view model_root);

// Checks the artifacts the runner needs and resolves the prompt map from
// config_sentence_transformers.json; fills *error with the first missing or
// unsupported item.
bool ResolveQwen3Embedding(std::string_view model_root,
                           std::map<std::string, std::string>* prompts,
                           std::string* error);

// Host-only weight artifact selection shared by the HIP loader
// (Engine::Impl::LoadWeights) and host tests. Inspects the directory for
// `model.safetensors` and `*.gguf` and reports which artifact the loader
// would serve, without touching the device.
//
// A directory holding both is rejected: an operator who copies a GGUF into
// an existing BF16 directory would otherwise silently serve BF16 vectors
// (unit-norm, HTTP 200) from the wrong weights. The multi-GGUF ambiguity is
// rejected the same way.
enum class WeightKind { kBf16, kGguf };
struct WeightSelection {
  WeightKind kind{WeightKind::kBf16};
  // Full path to the selected artifact: `dir/model.safetensors` or the
  // single `.gguf` file. A `.gguf` path is the quantized path (the served
  // Q8_0 opt-in; an all-F16 GGUF loads through the same path and converts
  // to BF16 at load).
  std::string path;
};
std::string WeightKindName(WeightKind kind);
bool SelectWeightArtifact(const std::string& dir, WeightSelection* out,
                          std::string* error);

}  // namespace gufo::models::qwen3_embedding
