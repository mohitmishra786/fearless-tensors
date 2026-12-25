#!/bin/sh
# Called by tools/measure.sh with OUT. Each library runs in a process of
# its own, with one thread, two, and all that the system offers.
set -eu
file=$OUT/products.csv
features=
libraries="tensor matrixmultiply faer"
if [ "$(uname -s)" = Linux ]; then
    sh tools/fetch-c-library.sh
    features=openblas,c
    libraries="$libraries openblas c"
    # OpenBLAS uses SVE on this processor. This name means NEON.
    if [ "$(uname -m)" = aarch64 ]; then
        libraries="$libraries openblas-neon"
    fi
fi
cargo build --release -p compare --features "$features"
sh tools/machine.sh release generic > "$file.part"
echo "library,threads,m,k,n,ghz,median_ns,low_ns,high_ns" \
    > "$file.rows"
all=$(getconf _NPROCESSORS_ONLN)
for library in $libraries; do
    case $library in
    *-neon) export OPENBLAS_CORETYPE=NEOVERSEN1 ;;
    *)      unset OPENBLAS_CORETYPE ;;
    esac
    for threads in 1 2 "$all"; do
        # matrixmultiply never uses more than four threads.
        if [ "$library" = matrixmultiply ] && [ "$threads" -gt 4 ]; then
            continue
        fi
        MATMUL_NUM_THREADS=$threads \
            target/release/products "$library" "$threads" > "$file.one"
        grep '^#' "$file.one" >> "$file.part" || true
        grep -v '^#' "$file.one" >> "$file.rows"
    done
done
cat "$file.rows" >> "$file.part"
rm "$file.rows" "$file.one"
mv "$file.part" "$file"
cat "$file"
