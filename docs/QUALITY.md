# Qwen3-Embedding-0.6B quality

Gufo's vectors match the sentence-transformers float32 reference at 0.99998 or
better on all four probes. [Benchmarks](BENCHMARKS.md) ·
[Implementation notes](README.md).

## Reference

Sentence-transformers 6.3.0 with torch 2.15.0, float32 on CPU, checkpoint
revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. Queries use
`prompt_name: query` (`Instruct: Given a web search query, retrieve relevant
passages that answer the query\nQuery:`), documents use no prompt, embeddings
are L2-normalised, similarity is cosine. The reference reproduces the model
card pair scores exactly: 0.7646, 0.1414, 0.1355, 0.6000.

| vector | input | reference tokens | served tokens | cosine |
| --- | --- | ---: | ---: | ---: |
| query-0 | What is the capital of China? | 26 | 27 | 0.999990 |
| query-1 | Explain gravity | 22 | 23 | 0.999988 |
| doc-0 | The capital of China is Beijing. | 7 | 8 | 0.999989 |
| doc-1 | Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun. | 30 | 31 | 0.999980 |

Reference tokens are the pieces route: the prompt prefix and the input
encoded separately and concatenated (see Caller convention below). Served
token counts include the appended pooling token `<|endoftext|>` (151643).
The reference holds 26, 22, 7 and 30 tokens without it; the runner encodes
the pieces without specials and appends that token, so 27, 23, 8 and 31
match the reference including the pooled position.

## Caller convention

Send the raw input and select the prompt with `"prompt_name": "query"` (or run
the server with `--default-prompt-name query`); send documents raw with no
prompt. Do not pre-concatenate the instruction into the input string. The
service keeps the prompt prefix and the input as separate parts and the runner
encodes each part on its own, so BPE never merges across the boundary. Encoding
the pre-concatenated `{prompt}{input}` string as one piece merges one pair on
`Query:Explain gravity` (21 vs 22 tokens) and drops that query to 0.9916
cosine against the reference, which fails the gate below. The golden fixture
stores the pieces (`prompt_name` plus `input`) and the test drives that same
route; there is no single-string `full_text` in the fixture.

## Tolerance

The golden gate requires per-vector cosine at or above 0.9999, the same bound
the `embeddinggemma-2` fixture uses. The measured worst of the four is
0.999980, so all four pass with margin. The fixture stores each reference
value with five significant digits, which moves a cosine by less than 1e-6.

The reference was produced on CPU in float32; the check runs on `gfx1151` via
the HIP engine. Reference versions: torch `2.15.0+cu132`, transformers
`5.26.0`, sentence-transformers `6.3.0`, python `3.13.18`,
platform `Linux-6.18.66-x86_64-with-glibc2.44`. Model
`Qwen/Qwen3-Embedding-0.6B`, revision `97b0c614`, dtype float32, device cpu.

## Reference-server comparison

Same four instructed inputs through a llama.cpp Q8_0 GGUF deployment of the
identical checkpoint on the same host, cosine against the same float32
reference (single run, four inputs, co-resident with chat): query-0 0.999401,
query-1 0.991228, doc-0 0.999624, doc-1 0.999561 (gufo BF16 0.999990,
0.999988, 0.999989, 0.999980 for comparison). Query-1 sits about an order of
magnitude further from the reference, which a single quantized run cannot
settle into a claim about either engine overall.

## Q8-quantized weights

The Q8 checkpoint (`tools/models/qwen3_embedding/quantize_q8.py` from the
pinned BF16 file: linears plus embedding as U8-packed block_q8_0, norms
BF16, 633,109,524 bytes / 0.5896 GiB) does not claim BF16 parity and is not
held to the 0.9999 gate above. Measured on CPU with torch `2.15.0+cpu` and
transformers `5.27.1`, dequantizing from the Q8 file bytes and running the
same four fixture sequences (ids plus pooling EOS, last-token L2-normalized)
against the committed float32 goldens:

| scope | query-0 | query-1 | doc-0 | doc-1 | worst |
| --- | ---: | ---: | ---: | ---: | ---: |
| linears Q8, embed BF16 | 0.999675 | 0.999610 | 0.999633 | 0.999551 | 0.999551 |
| linears Q8, embed Q8 (full artifact) | 0.999665 | 0.999608 | 0.999628 | 0.999561 | 0.999561 |

The per-tensor Q8_0 round-trip on the same checkpoint is worst 0.999925 and
mean 0.999985 cosine, so the end-to-end drop is the accumulated GEMM error,
not one bad tensor. The derived gate for the quantized path is per-vector
cosine at or above 0.9995: below both measured worsts (0.999551 and
0.999561) with margin, and well above the llama.cpp reference-server
query-1 outlier. The BF16 gate stays exactly 0.9999; a Q8 run must never be
reported against it. The Q8 numbers above are CPU measurements of the
quantization effect; on-device Q8 serving and residency were not measured
here (no `gfx1151` device on the measuring host).

## Goldens

Probes and reference vectors live in
`tests/fixtures/qwen3_embedding/embedding_golden.json`. The file records the
model, revision, implementation, library versions, prompts, the per-case
pieces (`prompt_name` plus `input`), token ids and reference vectors, and the
`convention` they follow.
`tools/models/qwen3_embedding/reference_embeddings.py` regenerates it from the
pinned checkpoint with sentence-transformers in float32 on CPU, encoding the
prompt prefix and each input separately.

`src/tests/embedding_golden_test.cpp` checks, with the model directory in
`GUFO_QWEN3_EMBEDDING_MODEL` (skips without one), that the tokenizer encodes
each prompt piece and input piece separately and concatenates to the
reference ids exactly, appends the pooling EOS, and that the engine vectors
meet the 0.9999 cosine bound in input order.

## Not covered

No MTEB or other retrieval benchmark, no 4B or 8B checkpoints, no device
besides `gfx1151`, no long-context set beyond the four probes, no
batching-versus-alone or order-independence check, no separate normalisation
error number beyond the cosine itself, and no engine pair-score table beyond
the reference's own reproduction of the card scores above.
