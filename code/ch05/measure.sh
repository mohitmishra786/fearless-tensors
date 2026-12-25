#!/bin/sh
# The same loops, where each one starts at a multiple of 64 bytes.
# tools/measure.sh calls this and sets OUT.
set -eu
RUSTFLAGS="-Cllvm-args=-align-loops=64" cargo build -q --release \
    -p ch05 --bin bench_checks --target-dir target/aligned
{ sh tools/machine.sh release generic; target/aligned/release/bench_checks; } |
    tee "$OUT/checks-aligned.csv"
