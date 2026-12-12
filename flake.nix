# Qwen3-Embedding Gufo source extension.
#
# This flake is the engine the estate builds its gufo runtime image from: it is
# upstream Gufo with this extension compiled in, exposed as a single package.
# The `gufo` input tracks upstream main, and flake.lock pins the exact revision,
# so the digest is reproducible at any commit even though the input moves. A
# scheduled update workflow advances the lock; see .github/workflows.
#
# Two interfaces are exported on purpose. `packages.default` is Gufo plus this
# extension, which is what the runtime image bundles. `lib.releaseVersion` is
# re-exported from Gufo because the image builder reads it off the engine input.
{
  description = "Qwen3-Embedding Gufo source extension";

  # Gufo's prebuilt dependencies (XRT, which CMake requires even for host
  # builds) come from Gufo's binary cache, not cache.nixos.org.
  nixConfig = {
    extra-substituters = [ "https://gufo.cachix.org" ];
    extra-trusted-public-keys = [
      "gufo.cachix.org-1:rfZe3n4lHINgyoACKzs5EthIZmBNvEyCCtufUpth0PE="
    ];
  };

  inputs.gufo.url = "github:gufo-org/gufo";

  # Tooling for the host-only checks below. Not part of the engine build; Gufo
  # brings its own pinned nixpkgs for that. Rolled on nixpkgs-unstable to match
  # an extension that tracks Gufo main; flake.lock pins the resolved snapshot.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs =
    { self, gufo, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      # Gufo with this extension compiled in. The override is how Gufo accepts
      # third-party extension sources; they are built against its SDK at image
      # build time, not installed at run time.
      engine = gufo.packages.${system}.default.override {
        extensions = [ self ];
      };
    in
    {
      packages.${system}.default = engine;

      lib = {
        releaseVersion = gufo.lib.releaseVersion;
        revision = gufo.lib.revision;
      };

      checks.${system} = {
        # Host-only, no GPU: the manifest and the golden fixture must parse and
        # carry the fields the build and the registry depend on. This is a fast
        # structural gate; it does not compile anything. The extension-probe
        # check below compiles the host code against the pinned Gufo and runs
        # the probe test. The numerical golden gate needs the Strix Halo device
        # and the checkpoint weights, so it runs on the hardware, not here.
        extension-manifest =
          pkgs.runCommand "extension-manifest" {
            nativeBuildInputs = [ pkgs.jq ];
            manifest = ./extension.json;
            fixture = ./tests/fixtures/qwen3_embedding/embedding_golden.json;
          } ''
            set -euo pipefail
            jq -e '.name and .version and (.targets | length > 0) and (.providers | length > 0)' \
              "$manifest" > /dev/null
            jq -e '(.cases | length > 0)
                   and (.inputs.queries | length > 0)
                   and (.inputs.documents | length > 0)
                   and ([.cases[].embedding | length] | unique == [1024])' \
              "$fixture" > /dev/null
            touch "$out"
          '';

        # Host-only compile-and-run gate against the pinned Gufo: configures
        # Gufo's cpu-test shape (BUILD_TESTING=ON, ENGINE_ENABLE_HIP=OFF) with
        # this extension selected via GUFO_EXTENSION_DIRS, builds only the
        # host test targets (probe, Q8 packing, GGUF offsets, weight selection
        # and install set), and runs
        # them through CTest. A Gufo update that breaks the extension's host
        # code fails here, which the manifest check above cannot catch. The
        # HIP golden test needs a GPU and stays on hardware; only
        # qwen3_embedding_probe, qwen3_embedding_q8,
        # qwen3_embedding_ggf_offsets, qwen3_embedding_weights and
        # qwen3_embedding_install_set run here
        # (the offsets test skips
        # without the 639 MB official artifact).
        #
        # Toolchain note: Gufo pins its own nixpkgs and Rust toolchain for
        # its hosted checks. This derivation reuses Gufo's prebuilt XRT (which
        # CMake requires even for host builds) from the pinned Gufo, and
        # otherwise builds with this flake's nixpkgs plus Gufo's vendored
        # Rust crates. A Gufo-side compiler bump that this nixpkgs cannot
        # carry will fail here and must be addressed by aligning toolchains.
        extension-probe =
          let
            vendor = pkgs.rustPlatform.importCargoLock {
              lockFile = gufo.outPath + "/Cargo.lock";
            };
          in
          pkgs.runCommand "extension-probe"
            {
              nativeBuildInputs = [
                pkgs.stdenv.cc
                pkgs.cmake
                pkgs.ninja
                pkgs.pkg-config
                pkgs.python3
                pkgs.icu
                pkgs.libwebp
                pkgs.libopus
                pkgs.openssl
                pkgs.libuuid
                pkgs.cargo
                pkgs.rustc
                gufo.packages.${system}.xrt-amdxdna
              ];
            } ''
            set -euo pipefail
            export HOME="$TMPDIR"
            export XILINX_XRT=${gufo.packages.${system}.xrt-amdxdna}/opt/xilinx/xrt
            export CARGO_HOME="$TMPDIR/cargo-home"
            mkdir -p "$CARGO_HOME"
            cat > "$CARGO_HOME/config.toml" <<EOF
            [source.crates-io]
            replace-with = "vendored-sources"
            [source.vendored-sources]
            directory = "${vendor}"
            [net]
            offline = true
            EOF
            mkdir -p "$TMPDIR/build"
            cmake -S "${gufo}" -B "$TMPDIR/build" -GNinja \
              -DCMAKE_BUILD_TYPE=RelWithDebInfo \
              -DBUILD_TESTING=ON \
              -DENGINE_ENABLE_HIP=OFF \
              -DGUFO_EXTENSIONS_FROM_LOCK=OFF \
              -DGUFO_EXTENSIONS=qwen3_embedding \
              -DGUFO_EXTENSION_DIRS="${self}"
            cmake --build "$TMPDIR/build" \
              --target qwen3_embedding_probe_test qwen3_embedding_q8_test qwen3_embedding_gguf_offsets_test qwen3_embedding_weights_test qwen3_embedding_install_set_test \
              --parallel "$NIX_BUILD_CORES"
            ctest --test-dir "$TMPDIR/build" \
              -R '^qwen3_embedding\.(probe|q8|ggf_offsets|weights|install_set)$' --output-on-failure
            touch "$out"
          '';
      };
    };
}
