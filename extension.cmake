# Qwen3-Embedding-0.6B model extension (out-of-tree).
#
# Host-only: configuration and probe. No HIP, so diagnostics and probes work on
# machines without a GPU. External extensions may only include their own
# directories and Gufo's public <gufo/ext/...> headers, and link
# gufo_ext_runtime and gufo_ext_core (plus gufo::qwen_family and gufo_ext_hip
# for the shared Qwen tokenizer and HIP headers); there is deliberately no
# gufo_core link. The host links ext_core for the GGUF reader the GGUF-only
# install set needs (shape and probe from metadata).
gufo_extension_target(
  NAME gufo_qwen3_embedding
  SOURCES
    src/config.cpp
    src/probe.cpp
    src/extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
)

# The engine, runner and provider registration (HIP-gated; the forward
# follows the Qwen3-Reranker structure with last-token pooling and L2
# normalisation). Links gufo_ext_core for the GGUF reader implementation
# (gufo/ext/gguf_reader.hpp); the reader enumerates the official artifact's
# tensors and hands their mapped bytes to the device uploads.
gufo_extension_target(
  NAME gufo_qwen3_embedding_hip
  SOURCES
    src/engine.cpp
    src/runner.cpp
    src/provider.cpp
  LINK_LIBRARIES
    gufo_qwen3_embedding
    gufo_ext_runtime
    gufo_ext_core
    gufo::qwen_family
    gufo_ext_hip
    hip::host
)
if(TARGET gufo_qwen3_embedding_hip)
  gufo_extension_hip_sources(gufo_qwen3_embedding_hip SOURCES src/hip/kernels.hip)
endif()

gufo_extension_target(
  NAME qwen3_embedding_probe_test
  SOURCES src/tests/probe_test.cpp
  LINK_LIBRARIES gufo_qwen3_embedding
)

# Host-only test for the GGUF-loaded weight path (no GPU, no model files):
# the packed-format helpers and the host converters against gufo's CPU
# dequant oracle, plus a synthetic in-memory GGUF file exercising the
# reader the loader uses (tensor enumeration, types, dims, mapped bytes).
# Links gufo_ext_runtime (like the golden test) so the oracle and reader
# headers' published transitive includes resolve, gufo_ext_core for the
# reader implementation, and gufo::qwen_family for the oracle
# implementation, like the golden test does for the tokenizer.
gufo_extension_target(
  NAME qwen3_embedding_q8_test
  SOURCES src/tests/q8_test.cpp
  LINK_LIBRARIES gufo_qwen3_embedding gufo_ext_runtime gufo_ext_core gufo::qwen_family
)

gufo_extension_target(
  NAME qwen3_embedding_gguf_offsets_test
  SOURCES src/tests/gguf_offsets_test.cpp
  LINK_LIBRARIES gufo_qwen3_embedding gufo_ext_runtime gufo_ext_core gufo::qwen_family
)

# Host-only test for weight artifact selection (no GPU, no model files):
# the same selector Engine::Impl::LoadWeights uses. A mixed directory
# (model.safetensors plus a .gguf) must fail with an error naming both files
# and stating which to remove; a GGUF-only directory must report the
# quantized (gguf) format.
gufo_extension_target(
  NAME qwen3_embedding_weights_test
  SOURCES src/tests/weights_test.cpp
  LINK_LIBRARIES gufo_qwen3_embedding
)

# CPU test for the model ids' install sets (no GPU, no model files): each id
# resolves to exactly one --model component installing only its pinned file,
# and nothing declares --tokenizer-model, so the removal in extension.json
# cannot silently regress.
gufo_extension_target(
  NAME qwen3_embedding_install_set_test
  SOURCES src/tests/install_set_test.cpp
  LINK_LIBRARIES gufo_qwen3_embedding gufo_ext_runtime gufo_ext_core
)

gufo_extension_target(
  NAME qwen3_embedding_embedding_golden_test
  SOURCES src/tests/embedding_golden_test.cpp
  LINK_LIBRARIES gufo_qwen3_embedding_hip gufo_ext_runtime gufo::qwen_family
)

if(TARGET qwen3_embedding_embedding_golden_test)
  target_compile_definitions(qwen3_embedding_embedding_golden_test PRIVATE
    GUFO_QWEN3_EMBEDDING_GOLDEN="${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/qwen3_embedding/embedding_golden.json")
endif()
if(TARGET qwen3_embedding_install_set_test)
  target_compile_definitions(qwen3_embedding_install_set_test PRIVATE
    QWEN3_EMBEDDING_SOURCE_DIR="${GUFO_EXTENSION_BUILD_ROOT}")
endif()

if(TARGET qwen3_embedding_probe_test)
  add_test(NAME qwen3_embedding.probe COMMAND qwen3_embedding_probe_test)
  set_tests_properties(qwen3_embedding.probe PROPERTIES
    LABELS "cpu;qwen3-embedding")
endif()
if(TARGET qwen3_embedding_q8_test)
  add_test(NAME qwen3_embedding.q8 COMMAND qwen3_embedding_q8_test)
  set_tests_properties(qwen3_embedding.q8 PROPERTIES
    LABELS "cpu;qwen3-embedding")
endif()
if(TARGET qwen3_embedding_gguf_offsets_test)
  add_test(NAME qwen3_embedding.ggf_offsets COMMAND qwen3_embedding_gguf_offsets_test)
  set_tests_properties(qwen3_embedding.ggf_offsets PROPERTIES
    LABELS "cpu;qwen3-embedding"
    SKIP_RETURN_CODE 77)
endif()
if(TARGET qwen3_embedding_weights_test)
  add_test(NAME qwen3_embedding.weights COMMAND qwen3_embedding_weights_test)
  set_tests_properties(qwen3_embedding.weights PROPERTIES
    LABELS "cpu;qwen3-embedding")
endif()
if(TARGET qwen3_embedding_install_set_test)
  add_test(NAME qwen3_embedding.install_set COMMAND qwen3_embedding_install_set_test)
  set_tests_properties(qwen3_embedding.install_set PROPERTIES
    LABELS "cpu;qwen3-embedding")
endif()
if(TARGET qwen3_embedding_embedding_golden_test)
  add_test(NAME qwen3_embedding.embedding_golden COMMAND qwen3_embedding_embedding_golden_test)
  set_tests_properties(qwen3_embedding.embedding_golden PROPERTIES
    LABELS "gpu;hip;gfx1151;qwen3-embedding-gpu;quality;external-model"
    RESOURCE_LOCK qwen3_embedding_model
    SKIP_RETURN_CODE 77)
endif()

# Source extensions own installation of their additional data and notices.
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/qwen3_embedding)
