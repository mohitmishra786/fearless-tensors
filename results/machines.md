# Machines

The processors behind the GitHub Actions runners, as recorded by
`.github/workflows/probe.yml` on 2026-12-25. It sampled `ubuntu-24.04`
eight times, `ubuntu-24.04-arm` six times, `macos-15` twice, and the others
once.

## Arm64

| Processor | Label | Samples | Cores | L1d | L2 | L3 | Line |
|---|---|---|---|---|---|---|---|
| Neoverse V3 | `ubuntu-24.04-arm` | 4 of 6 | 4 | 64 KiB | 3 MiB | 96 MiB | 64 bytes |
| Neoverse N2 | `ubuntu-24.04-arm` | 2 of 6 | 4 | 64 KiB | 1 MiB | 128 MiB | 64 bytes |
| Apple M1 (virtual) | `macos-15` | 2 of 2 | 3 | 128 KiB | 12 MiB | not reported | 128 bytes |

Both Neoverse processors have the instructions for int8 (`sdot`, `smmla`),
BF16, SVE and SVE2. The M1 has `sdot` and not `smmla`.

## x86-64

| Processor | Samples | Cores | L1d | L2 | L3 | AVX-512 and VNNI | AMX |
|---|---|---|---|---|---|---|---|
| AMD EPYC 7763 | 2 of 8 | 2, 4 threads | 32 KiB | 512 KiB | 32 MiB | no | no |
| AMD EPYC 9V74 | 2 of 8 | 2, 4 threads | 32 KiB | 1 MiB | 32 MiB | yes | no |
| AMD EPYC 9V45 | 1 of 8 | 2, 4 threads | 48 KiB | 1 MiB | 32 MiB | yes | no |
| Intel Xeon 6975P-C | 3 of 8 | 2, 4 threads | 48 KiB | 2 MiB | 480 MiB | yes | yes |

All of them have AVX2, FMA and F16C. The runner `macos-15-intel` has an Intel
Core i7-8700B with 4 cores, 32 KiB of L1d, 256 KiB of L2 and 12 MiB of L3.
`windows-2025` ran on an AMD EPYC 9V45.

The sizes are those of one cache. Other virtual machines share the L3 cache,
and a job cannot count on all of it. Eight samples do not show how often a
processor appears, and others may exist.

## Hardware counters

`perf stat` in user mode, with `perf_event_paranoid` set to -1:

| Processor | cycles, instructions, branch misses | L1d load misses | other |
|---|---|---|---|
| Neoverse V3 | yes | yes | L2 refills and dTLB misses |
| Neoverse N2 | yes | yes | L2 refills read 0 |
| Intel Xeon 6975P-C | yes | yes | dTLB misses |
| AMD EPYC, all three | no | no | none |

For cache misses on x86-64 the book uses Cachegrind.
