#!/bin/sh
# Build the page into target/page: two versions of the library, and the
# files of the model. Usage: sh code/chA/build.sh
set -eu
cd "$(dirname "$0")/../.."
models=${FEARLESS_MODELS:-models}
target=wasm32-unknown-unknown
mkdir -p target/page
# ANCHOR: build
cargo build --release --target $target -p chA
cp target/$target/release/page.wasm target/page/plain.wasm
RUSTFLAGS="-C target-feature=+simd128" \
    cargo build --release --target $target -p chA
cp target/$target/release/page.wasm target/page/simd.wasm
# ANCHOR_END: build
cp code/chA/page/index.html code/chA/page/story.mjs target/page/
cp "$models/stories15M.bin" "$models/tokenizer.bin" target/page/
