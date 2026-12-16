# Qwen3-Embedding 0.6B

Qwen3-Embedding-0.6B turns text into 1,024-dimensional vectors for search, clustering and classification. Gufo serves it through `POST /v1/embeddings` once this extension is built in.

## Files

```sh
gufo model install qwen3-embedding-0.6b
gufo model install qwen3-embedding-0.6b-q8_0
gufo model install qwen3-embedding-0.6b-f16
```

Three install sets serve the same 0.6B backbone; pick one per directory.
Costs below are download size and file count from `models.lock.json`, not
device memory or throughput, which were not measured here.

- `qwen3-embedding-0.6b`: the official BF16 safetensors checkpoint
  (`Qwen/Qwen3-Embedding-0.6B`). The default and behaves exactly as before.
  Ten files, 1207470234 bytes total; `model.safetensors` alone is
  1191586416 bytes.
- `qwen3-embedding-0.6b-q8_0`: the official Q8_0 GGUF artifact
  (`Qwen/Qwen3-Embedding-0.6B-GGUF`, file `Qwen3-Embedding-0.6B-Q8_0.gguf`).
  The opt-in quantized path. One file, 639150592 bytes, the smallest
download. Its install set holds only the GGUF file; the tokenizer comes
from the GGUF metadata, proven identical to the published `tokenizer.json`
on the committed fixtures.
- `qwen3-embedding-0.6b-f16`: the official F16 GGUF artifact (same
  `Qwen/Qwen3-Embedding-0.6B-GGUF` revision, file
  `Qwen3-Embedding-0.6B-f16.gguf`). The full-precision single-file path.
  One file, 1197629632 bytes. Same weights precision as the BF16
checkpoint with single-file convenience; the tokenizer likewise comes from
the GGUF metadata.

```sh
gufo serve embedding --model qwen3-embedding-0.6b-q8_0 \
  --served-model-name qwen3-embedding-0.6b
gufo serve embedding --model qwen3-embedding-0.6b-f16 \
  --served-model-name qwen3-embedding-0.6b
```

`--served-model-name` keeps the public model ID at `qwen3-embedding-0.6b`:
precision is not part of the serving contract, so downstream clients need
no change. The engine serves `model.safetensors` as BF16 and the single GGUF
as the precision its own bytes carry (`q8_0` or `f16`); both together fail
naming both files, and the load log prints format, path and device bytes. The
engine detects each linear tensor's GGML type, keeps Q8_0 weights packed
on the device and decodes the fp16 block scale in-kernel. Norms arrive as F32
and convert to BF16 at load. A mixed or unknown precision set is a hard error,
never a silent conversion. There is no bespoke packed-safetensors container
and no converter: Q8 loads only from the official GGUF file, BF16 only from
the official `model.safetensors`.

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

The checkpoint stores the query template as `query` in `config_sentence_transformers.json` with cosine similarity. GGUF install sets contain only the `.gguf` file; the extension uses the same template as its fallback, so all three install sets present queries identically. Do not pre-concatenate the instruction into the input string: the runner encodes the prompt prefix and the input as separate pieces, and a pre-concatenated single string merges one BPE pair on some queries and degrades their vectors (see [the caller convention](QUALITY.md#caller-convention)).

## Clients

OpenAI embeddings clients work once they send strings and the right model ID. A request for another model ID returns 404 `model_not_found`; `--served-model-name` adds names the server answers to.

## Limits

- Strix Halo (`gfx1151`) only: the kernels use its matrix instructions.
- The 4B and 8B embedding checkpoints are not supported. They come in several files and use wider backbones.

## Performance

See the [benchmarks](BENCHMARKS.md) and the [quality report](QUALITY.md).
