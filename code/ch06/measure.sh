#!/bin/sh
# Count misses with tools. tools/measure.sh calls this and sets OUT.
set -eu
bin=target/release/one_order
[ "$(uname)" = Linux ] || exit 0

if [ "$(uname -m)" = x86_64 ]; then
    # Cachegrind simulates a cache. We give it the one of the text.
    {
        sh tools/machine.sh release generic
        echo "order,n,misses"
        for n in 32 256 272; do
            for order in none ijp jip ipj pij jpi pji; do
                valgrind --tool=cachegrind --cache-sim=yes \
                    --D1=32768,8,64 --cachegrind-out-file=/dev/null \
                    $bin $order $n 2>&1 |
                    awk -v o=$order -v n=$n '/D1 +misses/ {
                        gsub(",", ""); print o "," n "," $4 }'
            done
        done
    } | tee "$OUT/cachegrind.csv"
else
    # The Arm runners let us read the counters of the processor.
    {
        sh tools/machine.sh release generic
        echo "order,n,event,count"
        for n in 32 256 272 1024; do
            for order in none ijp jip ipj pij jpi pji; do
                perf stat -x, -e l1d_cache_refill:u,l2d_cache_refill:u,cycles:u \
                    $bin $order $n 2>&1 >/dev/null | grep -E '^[0-9]+,' |
                    awk -F, -v o=$order -v n=$n '{ print o "," n "," $3 "," $1 }'
            done
        done
    } | tee "$OUT/counters.csv"
fi
