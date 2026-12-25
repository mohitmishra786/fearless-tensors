#!/bin/sh
# The products once more, built for processors with AVX2.
# tools/measure.sh calls this and sets OUT.
set -eu
[ "$(uname -m)" = x86_64 ] || exit 0
RUSTFLAGS="-Ctarget-cpu=x86-64-v3" cargo build -q --release \
    -p ch07 --bins --target-dir target/v3
for name in products blocks; do
    {
        sh tools/machine.sh release x86-64-v3
        "target/v3/release/bench_$name"
    } | tee "$OUT/$name-v3.csv"
done
