#!/bin/sh
# The measurements that need builds of their own. tools/measure.sh calls
# this and sets OUT.
set -eu
case $(uname -m) in
    x86_64) wide=x86-64-v3 ;;
    *) wide=native ;;
esac
bin=target/release

echo "== peak"
RUSTFLAGS="-Ctarget-cpu=$wide" cargo build -q --release -p ch04 \
    --bin peak --target-dir target/wide
{ sh tools/machine.sh release $wide; target/wide/release/peak; } |
    tee "$OUT/peak.csv"

echo "== zero, with optimization across crates"
cargo build -q --profile lto -p ch04 --bin bench_zero
{ sh tools/machine.sh lto generic; target/lto/bench_zero; } |
    tee "$OUT/zero-lto.csv"

echo "== profiles"
{
    sh tools/machine.sh several several
    echo "build,kernel,median_ns,low_ns,high_ns"
} > "$OUT/profiles.csv"
{
    sh tools/machine.sh several several
    echo "build,seconds,bytes"
} > "$OUT/builds.csv"
build() { # NAME PROFILE FOLDER FLAGS
    where=target/profile-$1
    rm -rf "$where"
    from=$(date +%s)
    RUSTFLAGS=$4 cargo build -q --profile "$2" -p ch04 --bin profiles \
        --target-dir "$where"
    to=$(date +%s)
    size=$(wc -c < "$where/$3/profiles" | tr -d ' ')
    echo "$1,$((to - from)),$size" >> "$OUT/builds.csv"
    "$where/$3/profiles" "$1" >> "$OUT/profiles.csv"
}
build dev dev debug ""
build release release release ""
build units16 units16 units16 ""
build lto lto lto ""
build wide release release "-Ctarget-cpu=$wide"
cat "$OUT/profiles.csv" "$OUT/builds.csv"

if [ "$(uname)" = Linux ]; then
    echo "== counters"
    { sh tools/machine.sh release generic
      echo "event,count"
      perf stat -x, -e cycles:u,instructions:u $bin/cycles 2>&1 >/dev/null |
          grep -E '^[0-9]+,' | awk -F, '{ print $3 "," $1 }'
    } > "$OUT/counters.csv" || true
    cat "$OUT/counters.csv"
fi
