# Nix practice

This repository is a Gufo source extension. Its flake is also the engine a
consumer builds a runtime image from: upstream Gufo with this extension compiled
in, exposed as one package. The decisions below are recorded so a reader outside
this project can follow why the flake is shaped the way it is.

## The Gufo input tracks main, the lock pins the revision

`inputs.gufo.url` points at the upstream `gufo` repository's default branch, so
the input moves as upstream moves. Reproducibility does not come from the URL,
it comes from `flake.lock`, which pins the exact revision the tree was resolved
against. A consumer that checks out a commit gets the revision that commit's
lock names, not whatever main happens to be that day.

Because the input floats, the lock needs advancing on a schedule or it rots.
`.github/workflows/update-gufo-pin.yml` runs weekly and on demand, advances the
lock to current main, and commits it. The input URL is never hand-edited to a
specific commit for this reason; tracking the branch plus a committed lock gives
a moving target that is still reproducible at every commit.

## What the flake exports, and why

`packages.default` is `gufo.packages.default.override { extensions = [ self ]; }`.
That override is the supported way to compile a third-party extension into a
Gufo build: extensions are built against Gufo's SDK at image build time, not
installed at run time, so the resulting package carries the model with it.

`lib.releaseVersion` and `lib.revision` are re-exported from Gufo. The image
builder reads the release version off the engine input to tag and label the
image, so an engine that does not present that attribute cannot be consumed by
it. Re-exporting keeps this flake a drop-in engine source for that builder
rather than a package-only flake it has to special-case.

## The extension must build against a tree without an in-tree copy

A duplicate extension name fails configuration. This extension provides
`qwen3_embedding`, so it must be built against a Gufo revision that does not
already contain an in-tree `qwen3_embedding` model. Today upstream main has no
such model, so main is a valid base. If that ever changes and the model lands in
core, this extension becomes redundant and should be retired in favour of the
in-tree copy rather than built alongside it.

## The checks are host-only; the numerical gate runs on hardware

`checks.extension-manifest` validates, on any machine, that the extension
manifest and the golden fixture parse and carry the fields the build and the
registry depend on: a name, a version, at least one target and provider, and
golden cases whose embeddings are all 1024 wide. It needs no GPU.

`checks.extension-probe` compiles the extension's host code against the pinned
Gufo and runs the host tests. It configures Gufo's cpu-test shape
(`BUILD_TESTING=ON`, `ENGINE_ENABLE_HIP=OFF`) with this extension selected via
`GUFO_EXTENSION_DIRS`, builds `qwen3_embedding_probe_test`,
`qwen3_embedding_q8_test`, `qwen3_embedding_gguf_offsets_test`,
`qwen3_embedding_weights_test` and `qwen3_embedding_install_set_test`, and
runs them
through CTest. A Gufo update that breaks the host code fails here, which the
manifest check cannot catch. The HIP golden test needs a GPU and stays out;
only the host tests run here (the offsets test skips without the 639 MB
official artifact).

The numerical golden gate is a different matter. It compares this extension's
vectors against a float32 reference on a fixed set of inputs, and it needs both
a Strix Halo device and the checkpoint weights. That runs on the hardware that
serves the model, not in continuous integration and not in the pin-update
workflow. Green host checks are not a quality pass; they are structural and
compile gates.

## The check tooling's nixpkgs is separate from the engine's

The `nixpkgs` input here provides the host build tooling for the checks. It
is pinned to a stable release channel. It is not the nixpkgs the engine builds
against; Gufo brings its own pinned nixpkgs and toolchain for that, so the
extension's build does not depend on this input's channel choice. The probe
check reuses Gufo's prebuilt XRT from the pinned Gufo (CMake requires it even
for host builds) and Gufo's vendored Rust crates; the flake's `nixConfig`
points at Gufo's binary cache for those. If a Gufo-side compiler bump moves
beyond what this nixpkgs carries, the probe check fails until the input is
aligned.
