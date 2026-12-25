"""The same products from Python: with loops, and through ctypes.

Prints rows for results/ch17/CPU/python.csv, in nanoseconds.
"""
import array
import pathlib
import random
import statistics
import time

import fearless

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
lib = fearless.load(ROOT / "target/release")


# ANCHOR: loops
def loops(a, b, m, k, n):
    """The product of chapter 1, in Python"""
    to = array.array("f", bytes(4 * m * n))
    for i in range(m):
        for j in range(n):
            to[n * i + j] = sum(
                a[k * i + p] * b[n * p + j] for p in range(k))
    return to
# ANCHOR_END: loops


def measure(way, n, f):
    calls = 1
    while True:
        start = time.perf_counter_ns()
        for _ in range(calls):
            f()
        if time.perf_counter_ns() - start > 2_000_000:
            break
        calls *= 2
    samples = []
    for _ in range(21):
        start = time.perf_counter_ns()
        for _ in range(calls):
            f()
        samples.append((time.perf_counter_ns() - start) / calls)
    low, median, high = statistics.quantiles(samples, n=4)
    print(f"{way},{n},{median:.1f},{low:.1f},{high:.1f}")


print("way,n,median_ns,low_ns,high_ns")
measure("nothing", 0, lib.fl_version)
random.seed(17)
for n in (4, 16, 64, 256):
    a, b = (array.array("f", (random.uniform(-1, 1) for _ in range(n * n))) for _ in "ab")
    measure("ctypes", n, lambda: fearless.matmul(lib, a, b, n, n, n))
    # The three parts of `matmul`: a new array, three views, the call
    measure("array", n, lambda: array.array("f", bytes(4 * n * n)))
    to = array.array("f", bytes(4 * n * n))
    measure("views", n, lambda: [fearless.view(x) for x in (a, b, to)])
    ready = [fearless.view(x) for x in (a, b, to)]
    measure("call", n, lambda: lib.fl_matmul(*ready, n, n, n))
    if n <= 64:
        assert max(abs(x - y) for x, y in zip(loops(a, b, n, n, n), fearless.matmul(lib, a, b, n, n, n))) < 1e-4
        measure("loops", n, lambda: loops(a, b, n, n, n))
