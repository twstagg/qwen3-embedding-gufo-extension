# Qwen3-Embedding Gufo extension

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

API floor: `>= 0.3.0` (uses the `gufo_ext_runtime`/`gufo_ext_hip` contracts
and the public `gufo::qwen_family` tokenizer library).

## Platforms

- Linux x86-64 on AMD Strix Halo (`gfx1151`): full inference, tested.
- Anywhere Gufo builds CPU-only: probes, `gufo diagnose` and the probe test;
  the GPU provider reports itself unavailable with a reason. Windows
  host-builds follow the same split; Windows inference is untested (see
  Quality gaps).

## Weight files

`Qwen/Qwen3-Embedding-0.6B` at revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, installed with:

```sh
gufo model install qwen3-embedding-0.6b
```

Only the single-file BF16 `model.safetensors` plus its tokenizer and
sentence-transformers files are supported (pinned in `models.lock.json`),
installed as `qwen3-embedding-0.6b`. The official Q8_0 GGUF artifact
(`Qwen/Qwen3-Embedding-0.6B-GGUF`) is served opt-in as
`qwen3-embedding-0.6b-q8_0` (see `docs/qwen3-embedding-0.6b.md`); the BF16
file stays the default.
Weights carry their own license (Apache-2.0); they are never bundled here.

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

- `0.1.0`: initial revision. Built against `9594b1cc`, recorded in `flake.nix`,
  which predates gufo-org/gufo#1777, so it is released against an engine that
  cannot yet serve this checkpoint until that change lands. Four float32 goldens
  at 0.99998 or better; throughput rows on `gfx1151` from a single co-tenant run.
