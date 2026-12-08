# Pinned Gufo source-extension package
#
# OPERATOR NOTE: re-pin `gufo` to the upstream merge commit of the core-fix
# PR `fix(qwen): require every Sequence stage to be inert` before publishing.
# That fix is the minimum Gufo revision this extension loads on (the
# checkpoint tokenizer is rejected without it), and this extension must build
# against a Gufo tree that does NOT contain an in-tree qwen3_embedding model
# (a duplicate extension name fails configuration). After editing, run
# `nix flake lock` to regenerate flake.lock, which is intentionally not
# shipped until the pin is decided.
{
  description = "Qwen3-Embedding Gufo source extension";
  # Pinned, not floating. 9594b1cc is the Gufo revision this extension was
  # built and tested against out of tree, and it is an ancestor of the
  # operator's engine branch that the estate builds from. Move it only together
  # with a release, since a floating pin means nobody can reproduce the digest.
  inputs.gufo.url = "github:gufo-org/gufo/9594b1cc818782fd72ece29d36990a4bae60f6e2";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self ];
    };
  };
}
