#!/bin/sh
# Run the benchmarks of a chapter on this machine. Each program named
# bench_* writes one file under results/chNN/CPU.
# Usage: tools/measure.sh CHAPTER
set -eu
cd "$(dirname "$0")/.."
ch=$1
out=$(sh tools/result_dir.sh "$ch")
mkdir -p "$out"
cargo build --release -p "ch$ch" --bins
for src in code/ch"$ch"/src/bin/bench_*.rs; do
    [ -e "$src" ] || continue
    name=$(basename "$src" .rs)
    file=$out/${name#bench_}.csv
    echo "== $file"
    sh tools/machine.sh release generic > "$file.part"
    "target/release/$name" >> "$file.part"
    mv "$file.part" "$file"
    cat "$file"
done
if [ -f "code/ch$ch/measure.sh" ]; then
    OUT=$out sh "code/ch$ch/measure.sh"
fi
