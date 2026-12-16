# Qwen3-Embedding 0.6B, gufo extension

A Gufo source extension serving `Qwen/Qwen3-Embedding-0.6B` through
`POST /v1/embeddings`: probe, config, last-token-pooling HIP engine, runner,
tokenizer fixtures and quality evidence. New models start as extensions in
their own repository; this is that repository. Usage is in
[docs/qwen3-embedding-0.6b.md](docs/qwen3-embedding-0.6b.md), quality evidence
in [docs/QUALITY.md](docs/QUALITY.md).

## Maintainer

Tristin Stagg, GitHub [@twstagg](https://github.com/twstagg).

## Supported Gufo revisions

Minimum: a Gufo revision whose shared Qwen tokenizer accepts this checkpoint's
Sequence-wrapped ByteLevel post-processor, or every load fails. That acceptance is
proposed in
[gufo-org/gufo#1777](https://github.com/gufo-org/gufo/pull/1777).
Pin the exact revision in `flake.lock` and record it in the release history
below when publishing. The extension needs no other engine change.

API floor: `>= 0.3.93` (uses the `gufo_ext_runtime`/`gufo_ext_hip` contracts
and the public `gufo::qwen_family` tokenizer library; 0.3.93 is the first host
API revision carrying the GGUF `qwen2` pre-tokenizer mapping from
gufo-org/gufo#1970, commit `12dbb0d9`).

## Platforms

- Linux x86-64 on AMD Strix Halo (`gfx1151`): full inference, tested.
- Anywhere Gufo builds CPU-only: probes, `gufo diagnose` and the probe test;
  the GPU provider reports itself unavailable with a reason. Windows
  host-builds follow the same split; Windows inference is untested (see
  Quality gaps).

## Weight files

`Qwen/Qwen3-Embedding-0.6B` at revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` and `Qwen/Qwen3-Embedding-0.6B-GGUF`
at revision `370f27d7550e0def9b39c1f16d3fbaa13aa67728`, installed with:

```sh
gufo model install qwen3-embedding-0.6b
gufo model install qwen3-embedding-0.6b-q8_0
gufo model install qwen3-embedding-0.6b-f16
```

The BF16 `model.safetensors` plus its tokenizer and sentence-transformers
files is the default (`qwen3-embedding-0.6b`, ten files, 1207470234 bytes);
the official Q8_0 GGUF (`Qwen3-Embedding-0.6B-Q8_0.gguf`, one file,
639150592 bytes) and F16 GGUF (`Qwen3-Embedding-0.6B-f16.gguf`, one file,
1197629632 bytes) are opt-in single-file ids with tokenizer from GGUF
metadata (see `docs/qwen3-embedding-0.6b.md`); the BF16 file stays the
default. Weights carry their own license (Apache-2.0); they are never bundled
here.

## Build

Against a Gufo checkout (or inside `nix develop`):

```sh
cmake --preset gpu-test -DGUFO_EXTENSION_DIRS=/absolute/path/to/qwen3-embedding-gufo-extension
cmake --build --preset gpu-test --target gufo qwen3_embedding_probe_test qwen3_embedding_embedding_golden_test --parallel 4
ctest --preset gpu-full -R '^qwen3_embedding\.' --output-on-failure
build/gpu-test/gufo diagnose --section extensions --json
```

A CPU-only build still runs the probe test and reports the GPU provider as
unavailable, with a reason.

## Quality gaps

No MTEB or other retrieval benchmark, no 4B/8B checkpoints, no device besides
`gfx1151`, no long-context set beyond the four golden probes, no
batching-versus-alone or order-independence check, and no Windows inference
run. The golden GPU test skips without a model directory and real weights;
a skip is not a pass. See [docs/QUALITY.md](docs/QUALITY.md#not-covered).

## Release history

- `0.2.1`: fix the query prompt on GGUF-only installs. A GGUF install set
  ships only its single `.gguf` file and no `config_sentence_transformers.json`;
  the fallback now returns the released checkpoint's exact `query` template,
  `Instruct: Given a web search query, retrieve relevant passages that answer
  the query\nQuery:`, matching the BF16 path. Version 0.2.0 used the bare
  instruction text without the `Instruct:` prefix or `\nQuery:` suffix, so
  Q8_0 and F16 query embeddings differed silently from BF16. Raises the API
  floor to `>= 0.3.93`, the first host revision carrying gufo-org/gufo#1970
  (commit `12dbb0d9`); `flake.lock` pins Gufo `adb90a36`. Host checks and the
  host build pass; GPU numerical measurements were not rerun for this release.
- `0.2.0`: single-file GGUF ids with tokenizer from GGUF metadata. `qwen3-embedding-0.6b-q8_0` installs only `Qwen3-Embedding-0.6B-Q8_0.gguf` (639150592 bytes) and new `qwen3-embedding-0.6b-f16` installs only `Qwen3-Embedding-0.6B-f16.gguf` (1197629632 bytes); the loader reads shape and tokenizer from the GGUF, relying on the engine's `QwenTokenizer::CreateFromGguf` with the `qwen2` mapping from gufo-org/gufo#1970. Mixed `model.safetensors` plus `.gguf` still fails naming both files, and the loader logs format, path and device bytes. Serving page lists artifact size and file count only; unreproduced 21 versus 22 token and 0.9916 cosine claims removed after CPU check showed 22 versus 22 identical ids.
- `0.1.0`: initial revision. Built against `9594b1cc`, recorded in `flake.nix`,
  which predates gufo-org/gufo#1777, so it is released against an engine that
  cannot yet serve this checkpoint until that change lands. Four float32 goldens
  at 0.99998 or better; throughput rows on `gfx1151` from a single co-tenant run.
