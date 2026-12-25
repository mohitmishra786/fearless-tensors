#!/bin/sh
# Called by tools/measure.sh with OUT. The same products from Python.
set -eu
file=$OUT/python.csv
cargo build --release -p fearless
sh tools/machine.sh release generic > "$file.part"
echo "# python: $(python3 -c 'import platform; print(platform.python_version())')" >> "$file.part"
python3 code/ch17/border.py >> "$file.part"
mv "$file.part" "$file"
cat "$file"
