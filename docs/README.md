# Qwen3-Embedding-0.6B implementation notes

Developer detail behind the [usage guide](qwen3-embedding-0.6b.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)

Supported target: `Qwen/Qwen3-Embedding-0.6B` revision `97b0c614`, the
single-file BF16 `model.safetensors` with its tokenizer and
sentence-transformers files (`models.lock.json`). The probe claims a directory
whose `config.json` names `Qwen3ForCausalLM`, that holds `model.safetensors`,
and whose `1_Pooling/config.json`, `config_sentence_transformers.json`,
README or directory name marks it as the embedding model; a plain Qwen3
language model and the matching reranker template are not claimed. Resolve
then refuses any shape other than 28 layers, hidden 1,024, 16 query and 8 KV
heads of 128, intermediate 3,072 and tied embeddings.

This extension needs a Gufo whose shared Qwen tokenizer accepts the
checkpoint's Sequence-wrapped ByteLevel decoder and post-processor (the
upstream `fix(qwen): require every Sequence stage to be inert` change). The
extension builds against that Gufo through the public `gufo::qwen_family`
library and the `gufo_ext_runtime`/`gufo_ext_hip` contracts only.

## Origin

Model definition mirrors the in-tree `qwen3_reranker` extension: same manifest
shape, same host layout (`config`, `probe`, `extension`, `provider`, `runner`),
same 28-layer Qwen3 backbone. The pooling contract follows the official
checkpoint: last-token pooling with L2 normalisation.

## Serving

`src/provider.cpp` registers the embedding provider; on a build without HIP,
`src/extension.cpp` registers probe and resolve only, so `gufo diagnose` and
the probe work without a GPU.

The runner takes the whole request in one call. The service prefixes the
`query` prompt (or nothing for documents) as a separate text part, and the
runner encodes every text part on its own before concatenating the id
streams, without specials; see [the caller convention](QUALITY.md#caller-convention).
It then appends the post-processor EOS `<|endoftext|>` (151643) for
last-token pooling, enforces the 8,192-token window including that token,
reads the last-token hidden state and returns the L2-normalized vector. The
HIP forward reuses the reranker backbone kernels with bare tensor names
(`embed_tokens.weight`, `layers.*`, `norm.weight`) matching the embedding
checkpoint.

## Numerical contract

Last-token hidden state with L2 normalisation against the
sentence-transformers float32 reference: per-vector cosine at or above
0.9999, token ids exact for the pieces route including the appended pooling
EOS. See [QUALITY.md](QUALITY.md) for the four measured vectors and the golden
gate, and [BENCHMARKS.md](BENCHMARKS.md) for the served timings.

## Tests

| Target | What it checks |
| --- | --- |
| `qwen3_embedding_probe_test` | Probe and resolve on synthetic model directories (CPU, CTest `qwen3_embedding.probe`) |
| `qwen3_embedding_weights_test` | Weight selection on synthetic directories: mixed `model.safetensors` plus `.gguf` fails naming both files, GGUF-only reports the quantized format (CPU, CTest `qwen3_embedding.weights`) |
| `qwen3_embedding_install_set_test` | Each model id resolves to exactly one `--model` component installing only its pinned file, and nothing declares `--tokenizer-model` (CPU, CTest `qwen3_embedding.install_set`) |
| `qwen3_embedding_embedding_golden_test [--model DIR]` | GPU: tokenizer pieces-route ids exact and engine vectors at or above 0.9999 cosine on the four golden probes; CTest `qwen3_embedding.embedding_golden` (label `qwen3-embedding-gpu`) runs with the model directory in `GUFO_QWEN3_EMBEDDING_MODEL`, and skips without one |
