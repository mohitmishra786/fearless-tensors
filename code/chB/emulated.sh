#!/bin/sh
# Run the tests of appendix B on processors that this machine is not.
# Needs tools/fetch-emulators.sh and the nightly compiler. On Arm it also
# compares the output with the one in the book. Usage: emulated.sh [--write]
set -eu
cd "$(dirname "$0")/../.."
root=$PWD
nightly="cargo +$(cat tools/nightly.txt)"
package="--manifest-path code/chB/nightly/Cargo.toml --target-dir target/nightly"
case $(uname -s)-$(uname -m) in
# ANCHOR: x86
Linux-x86_64)
    runner="$root/emulators/sde/sde64 -spr --"
    export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="$runner"
    export NEED="avx512 amx"
    cargo test --release -p chB
    $nightly test --release --locked $package ;;
# ANCHOR_END: x86
Linux-aarch64)
    $nightly build --release --locked $package --bins
    out=$(mktemp)
    # ANCHOR: arm
    for bits in 128 256 512 2048; do
        length="sve-default-vector-length=$((bits / 8))"
        runner="$root/emulators/qemu-aarch64 -cpu max,$length"
        CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER=$runner \
            NEED=sve $nightly test --release --locked $package
        $runner target/nightly/release/lengths >> "$out"
    done
    # ANCHOR_END: arm
    cat "$out"
    book=results/chB/output/lengths.txt
    if [ "${1:-}" = --write ]; then cp "$out" "$book"; else diff "$book" "$out"; fi ;;
*)  echo "no emulator for wide vectors on this system" ;;
esac
