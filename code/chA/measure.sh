#!/bin/sh
# Called by tools/measure.sh with OUT. The model in Node.
set -eu
sh tools/fetch-model.sh > /dev/null
sh code/chA/build.sh
file=$OUT/tokens.csv
sh tools/machine.sh release generic > "$file.part"
echo "# node: $(node --version)" >> "$file.part"
for name in simd plain; do
    echo "# $name.wasm: $(wc -c < target/page/$name.wasm | tr -d ' ') bytes" >> "$file.part"
done
node code/chA/bench.mjs target/page >> "$file.part"
mv "$file.part" "$file"
cat "$file"
