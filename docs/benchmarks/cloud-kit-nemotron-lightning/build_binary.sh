#!/bin/bash
# The static x86_64-musl build of the nemotron-ring-node and nemotron-ring-bundle examples from the repository's committed files, into this folder. Run by build_binary.py through WSL.
# ONE build folder (the owner's rule of 2026-11-22): /opt/mesh-moe-nemotron-target, always. Before a build the old build of this project's own crates is deleted there (the libraries of other people do not change and stay, so the
# build takes minutes, not an hour); nothing else is ever built into another folder, and the old copies of the two programs are deleted before the new ones are copied.
set -eu
export CARGO_HOME=/opt/mesh-moe-build-tools/cargo RUSTUP_HOME=/opt/mesh-moe-build-tools/rustup
export PATH=/opt/mesh-moe-build-tools/cargo/bin:/usr/bin:/bin
export CARGO_TARGET_DIR=/opt/mesh-moe-nemotron-target
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}  # where this script is kept: .local-lab/NAME/ of the repository (or set REPO)
cd $REPO
# the old build of our own crates (and any build of the host target or of the debug profile that is not ours to keep) goes first
nice -n 19 cargo clean --release --offline --target x86_64-unknown-linux-musl -p mesh-engine -p mesh-model -p mesh-peer || true
rm -rf "$CARGO_TARGET_DIR/release" "$CARGO_TARGET_DIR/debug" "$CARGO_TARGET_DIR/doc"
for NAME in nemotron-ring-node nemotron-ring-bundle; do rm -f "$REPO/.local-lab/nemotron-lightning/$NAME"; done
nice -n 19 cargo build --release --offline --target x86_64-unknown-linux-musl -p mesh-peer --features real-model --example nemotron-ring-node -j 6
nice -n 19 cargo build --release --offline --target x86_64-unknown-linux-musl -p mesh-model --example nemotron-ring-bundle -j 6
for NAME in nemotron-ring-node nemotron-ring-bundle; do
  BIN=$CARGO_TARGET_DIR/x86_64-unknown-linux-musl/release/examples/$NAME
  cp "$BIN" $REPO/.local-lab/nemotron-lightning/$NAME
  ls -l "$BIN"
  file "$BIN" | cut -c1-200
done
du -sh "$CARGO_TARGET_DIR"
