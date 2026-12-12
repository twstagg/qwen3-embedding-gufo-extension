# Qwen3-Embedding 0.6B

Qwen3-Embedding-0.6B turns text into 1,024-dimensional vectors for search, clustering and classification. Gufo serves it through `POST /v1/embeddings` once this extension is built in.

## Files

Only two checkpoints are supported. The official BF16 safetensors
checkpoint (`Qwen/Qwen3-Embedding-0.6B`) is the default and behaves exactly
as before:

```sh
gufo model install qwen3-embedding-0.6b
```

The official Q8_0 GGUF artifact (`Qwen/Qwen3-Embedding-0.6B-GGUF`, file
`Qwen3-Embedding-0.6B-Q8_0.gguf`) is the opt-in quantized path:

```sh
gufo model install qwen3-embedding-0.6b-q8_0
gufo serve embedding --model qwen3-embedding-0.6b-q8_0
```

The engine detects each linear tensor's GGML type, keeps quantized Q8_0 weights
packed on the device, and decodes them in-kernel. The GGUF file stores
norms as F32 and converts them to BF16 at load, as do F16 weights; no
quantized weight is expanded to BF16. A mixed or unknown
precision set is a hard error, never a silent conversion. A directory
holding both `model.safetensors` and a `.gguf` file fails to load with an
error naming both files: remove one format and keep the other. There is no
bespoke packed-safetensors container and no converter: Q8 loads only from
the official GGUF file, BF16 only from the official `model.safetensors`.

Validation: BF16 holds the 0.9999 per-vector cosine gate (measured worst
0.999980, n=4); Q8 holds the 0.9995 gate (CPU worst 0.99956323, on-device
`gfx1151` worst 0.99956075, n=4; 6.3e-05 below the CPU worst). Residency by
system memory accounting is 0.99 GB quantized against 1.59 GB BF16. Full
tables are in the [quality report](QUALITY.md#q8-quantized-weights); device
decoder bit-equality against the CPU oracle is not asserted. The served
model name stays `qwen3-embedding-0.6b` in both precisions; the container
log records the active format, artifact path and loader-accounted
device bytes at load.

Provenance: the pinned sha256 for `Qwen3-Embedding-0.6B-Q8_0.gguf` is
self-attested by whoever produced the file and is not independently
confirmed by any check in this repo, and the quantizer toolchain revision
that produced the upstream artifact is not recorded.

## Run

```sh
gufo serve embedding --model qwen3-embedding-0.6b
curl -sS http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-embedding-0.6b","input":["What causes the northern lights?"],"prompt_name":"query"}'
```

`input` is a string or an array of up to 2,048 inputs. Vectors are normalized, so cosine similarity and dot product give the same ranking. `encoding_format` is `float` (the default) or `base64`.

Each input can hold up to 8,192 tokens. A longer one returns 400 `context_length_exceeded`, unless the request sets `"truncate": true` to keep its first tokens. Send text, not token IDs: Gufo refuses token arrays, because they come from another model's tokenizer.

## Task prefixes

The model was trained with an instruction on the query. Send the raw query and select the template with `"prompt_name": "query"`, or run the server with `--default-prompt-name query` and send raw inputs. The document prompt is empty. Changing the prefix changes every vector, so rebuild the index.

| Use | Query | Document |
| --- | --- | ---: |
| Retrieval | `{text}` with `prompt_name: query` | `{text}` |

The checkpoint stores the query template as `query` in `config_sentence_transformers.json` with cosine similarity. Do not pre-concatenate the instruction into the input string: the runner encodes the prompt prefix and the input as separate pieces, and a pre-concatenated single string merges one BPE pair on some queries and degrades their vectors (see [the caller convention](QUALITY.md#caller-convention)).

## Clients

OpenAI embeddings clients work once they send strings and the right model ID. A request for another model ID returns 404 `model_not_found`; `--served-model-name` adds names the server answers to.

## Limits

- Strix Halo (`gfx1151`) only: the kernels use its matrix instructions.
- The 4B and 8B embedding checkpoints are not supported. They come in several files and use wider backbones.

## Performance

Measured December 7, 2026 on Strix Halo against the sentence-transformers
float32 reference: four probes agree at 0.99998 or better, and five served
workloads run 4,390 to 20,100 tok/s. See the [benchmarks](BENCHMARKS.md) and the [quality report](QUALITY.md).
