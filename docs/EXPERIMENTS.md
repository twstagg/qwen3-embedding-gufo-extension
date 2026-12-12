# Qwen3-Embedding-0.6B experiments

Decisions behind the definition and forward.

## Taken

- **Same 28-layer Qwen3 backbone as the 0.6B reranker.** Both checkpoints
  report `Qwen3ForCausalLM`, 28 layers, hidden 1,024, 16 query and 8 KV heads
  of 128, intermediate 3,072 and tied embeddings, so the reranker GEMM and
  attention path applies with a pooling head instead of the yes/no logits.
- **Single-file 0.6B only.** The 0.6B embedding ships one `model.safetensors`;
  the 4B and 8B checkpoints are sharded and wider, like the larger rerankers
  the server already refuses.
- **Last-token pooling, L2 normalised.** The checkpoint `1_Pooling/config.json`
  sets `pooling_mode_lasttoken` true and every other mode false; the README
  normalises with `F.normalize(embeddings, p=2, dim=1)`.
- **Query instruction, empty document prompt.** `config_sentence_transformers.json`
  stores `query` as `Instruct: ...\nQuery:` with cosine similarity and
  `document` as empty; the README builds queries with
  `Instruct: {task}\nQuery:{query}` and documents raw.
- **Prompt prefix and input encoded as separate pieces.** The service keeps
  the resolved prompt and the input as separate text parts, and the runner
  encodes each part on its own before concatenating the id streams, matching
  the sentence-transformers reference. CPU check with transformers 5.27.1 on
  the pinned revision shows both the pieces route and the pre-concatenated
  string encode `Query:Explain gravity` to 22 tokens with identical ids, so no
  merge was observed; the pieces route is kept because it reproduces the
  reference ids exactly (see [QUALITY.md](QUALITY.md#caller-convention)).
- **HIP forward on the reranker backbone.** Same 28-layer GEMM and attention
  path with a last-token pooling head and host-side L2 normalisation. Bare
  tensor names match the embedding checkpoint, and the runner appends the
  post-processor EOS for the pooled position.

## Not taken

- **Mean pooling.** The pooling config rules it out.
