#!/bin/sh
# Called by tools/measure.sh with OUT. The programs for the nightly
# compiler, on the real processor.
set -eu
nightly=$(cat tools/nightly.txt)
rustup toolchain install "$nightly" --profile minimal > /dev/null 2>&1
package="--manifest-path code/chB/nightly/Cargo.toml --target-dir target/nightly"
cargo +"$nightly" build --release $package --bins
file=$OUT/nightly.csv
sh tools/machine.sh release generic | grep -v '^# rustc' > "$file.part"
echo "# rustc: $nightly" >> "$file.part"
echo "# sve: $(target/nightly/release/lengths)" >> "$file.part"
target/nightly/release/bench_nightly >> "$file.part"
mv "$file.part" "$file"
cat "$file"
