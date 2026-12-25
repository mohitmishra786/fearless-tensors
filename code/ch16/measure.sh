#!/bin/sh
# Called by tools/measure.sh with OUT. The reference program, built in
# the ways that its Makefile offers. It prints its own speed.
set -eu
file=$OUT/reference.csv
sh tools/machine.sh release generic > "$file.part"
echo "build,threads,tokens_per_s" >> "$file.part"
threads=$(getconf _NPROCESSORS_ONLN)
for build in run runfast runnative runomp runpassive; do
    case $build in
    run)       flags=-O3 use=1 ;;
    runfast)   flags=-Ofast use=1 ;;
    runnative) flags="-Ofast -march=native" use=1 ;;
    *)         flags="-Ofast -fopenmp -march=native" use=$threads
               [ "$(uname -s)" = Linux ] || continue ;;
    esac
    # Threads without work look for some first, or they sleep at once.
    unset OMP_WAIT_POLICY
    if [ "$build" = runpassive ]; then export OMP_WAIT_POLICY=PASSIVE; fi
    # shellcheck disable=SC2086
    cc $flags -w -o "target/$build" models/run.c -lm
    for sample in 1 2 3 4 5; do
        OMP_NUM_THREADS=$use "target/$build" models/stories15M.bin \
            -z models/tokenizer.bin -t 0 -n 101 2>&1 > /dev/null |
            sed -n "s/^achieved tok.s: /$build,$use,/p" >> "$file.part"
    done
done
mv "$file.part" "$file"
cat "$file"
