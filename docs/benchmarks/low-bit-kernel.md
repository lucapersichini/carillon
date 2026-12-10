# A whole low-bit expert at 4/5 bits takes 0.10 ms from memory, 2.7 times less than split12; waking the helpers once saves 10%; two rows at a time make it faster from the cache and slower from memory

2026-11-04, fiftieth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-143](performance-index.md). The fourth test of [ADR 0097](../adr/0097-low-bit-weights-what-is-tested.md): the owner's order after the quality was the kernel. Machine-readable summary: [low-bit-kernel-results.json](low-bit-kernel-results.json); the raw files stay in ignored local storage.

## What was run

`kernel-bench` (new, laboratory) on three non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (AMD EPYC 9R14: AVX-512 F, BW and VNNI, no AVX-VNNI), the glibc build of the committed tree `3c61ca2` (the tests of the library, 125, passed on Linux first). The setting is `4/5` (gate and up 4 bits, down 5: the candidate of [PERF-142](low-bit-better-quantizer.md), 5.04 bits a weight). One expert of the real shape (2,048 wide, 1,024 inner, authored weights) in a bank of 16 experts (3.96 MB each, beyond the caches: **from memory**) and in a bank of one (**from the cache**), 1, 2 and 4 threads, one token a call, 15 rounds with the order of the methods rotated and reversed, the median of the rounds, then the median of the three nodes.
The plans: the **kernel**, which gives the same bits in every case (the integer sums are exact, the floating-point sums run in the same order per row) — `one-row` (what PERF-141 and PERF-142 ran: one chain of fused multiply-adds per row), `rows2` (two rows at a time, two independent chains, the input loaded once), `vnni2` (the same with the VNNI multiply-add; AVX-512 VNNI on 256-bit vectors on these nodes), `avx512` (the codes of a group in one 512-bit vector, folded to the same eight lanes) — and the **wakes**: the helper threads woken twice (once for gate and up, once for down) or once for both phases (`parallel_phases`: the helpers take the chunks of the first phase, wait a few microseconds while the caller makes the quantized hidden activation, and take the chunks of the second). Split12 is timed with them as the reference.

## Result 1: the checks

Every plan gives the same bits as the first for 1, 2, 3 and 4 threads (20 calls each, on three experts a node: 12 of 12 checks), and every kernel is within 8e-6 of the scalar reference. **The 512-bit kernel, written without a CPU to run it on, passed on its first run on the nodes.**

## Result 2: the times

Milliseconds a call, median of the three nodes (the nodes agree to within 7%):

| Plan | From memory, 1 thread | 2 | 4 | From the cache, 1 thread | 2 | 4 |
|---|---:|---:|---:|---:|---:|---:|
| split12 (reference) | 0.3375 | 0.2748 | 0.2735 | 0.2886 | 0.1716 | 0.1055 |
| **`one-row`, two wakes** (as PERF-141, 142) | 0.2696 | 0.1594 | **0.1020** | 0.2353 | 0.1322 | **0.0798** |
| `one-row`, **one wake** | 0.2685 | 0.1525 | **0.0919** | 0.2356 | 0.1283 | **0.0740** |
| `rows2`, two wakes | 0.4963 | 0.2637 | 0.1516 | 0.2021 | 0.1128 | 0.0704 |
| `rows2`, one wake | 0.4944 | 0.2616 | 0.1480 | 0.2017 | 0.1083 | 0.0643 |
| `vnni2`, two wakes | 0.4784 | 0.2554 | 0.1490 | **0.1847** | 0.1039 | 0.0657 |
| `vnni2`, one wake | 0.4781 | 0.2532 | 0.1451 | 0.1845 | 0.0999 | **0.0602** |
| `avx512`, two wakes | 0.4535 | 0.2474 | 0.1395 | 0.2098 | 0.1163 | 0.0716 |
| `avx512`, one wake | 0.4575 | 0.2462 | 0.1366 | 0.2114 | 0.1133 | 0.0669 |

Against `one-row` with two wakes, 4 threads:

| Plan | From memory | From the cache |
|---|---:|---:|
| `one-row`, one wake | **-9.9%** | **-7.3%** |
| `rows2`, one wake | +45% | -19% |
| `vnni2`, one wake | +42% | -25% |
| `avx512`, one wake | +34% | -16% |

What the numbers say:

- **The first plan is already 2.68 times faster than split12 from memory** (0.1020 against 0.2735 ms), and from the cache 1.32 times.
- **One wake of the helpers saves 10% from memory and 7% from the cache** with 4 threads, 4% and 3% with 2 threads, nothing with one (no helpers).
- **Two rows at a time are faster from the cache** (the single chain of fused multiply-adds was the limit there: on one thread `rows2` takes 14% less, `vnni2` 21% less, `avx512` 11% less; with 4 threads and one wake `vnni2` takes 25% less) **and much slower from memory** (1.84 times on one thread, 1.49 on four). The 512-bit vector is no faster than the 256-bit one on these cores (it is done as two halves), as predicted.
- **The cause of the memory result is not measured.** The likely one: the two rows of a pair are neighbours, a kilobyte apart, and are read alternately inside one 4 KB page; the prefetchers of the nodes follow one sequential stream per page well and two interleaved ones badly. The fifth test pairs row `i` with row `i + 32`, a range apart, which leaves each an ordinary stream.
- **The expert is faster than PERF-140 measured**: `4/5`, with more bytes than 4 bits, takes 0.102 ms from memory with 4 threads where the plain 4 bits took 0.155 in PERF-140. The difference between that build (musl) and this one (glibc, whose allocator the per-call buffers of the expert hit) is a candidate; it is not measured.

## Against the prediction written first (ADR 0097)

| What | Predicted | Measured |
|---|---|---|
| All plans give the same bits | 97% | **yes** (12 of 12) |
| The 512-bit kernel passes the first time | 80% | **yes** |
| `one-row`, two wakes, 4 threads, from memory / from the cache | 0.165 (0.14 to 0.20) / 0.125 (0.11 to 0.15) | **0.1020 / 0.0798**: below the ranges |
| `one-row`, one thread, from the cache | 0.28 (0.25 to 0.32) | 0.2353: below |
| One wake against two (4 threads, from the cache / from memory) | -0.02 (-0.005 to -0.04) / -0.015 | -0.0058 / -0.0101 ms (in the range) |
| `rows2` against `one-row`, one thread, from the cache | -20% (-5% to -40%) | **-14%** |
| `rows2` against `one-row`, 4 threads, from memory | -5% (+2% to -12%) | **+49%**: far outside |
| `vnni2` against `rows2` / `avx512` against `rows2` | -3% (-10% to +3%) / -3% (-15% to +10%) | -9% / +4% (from the cache, one thread) |
| Best plan against the first, from memory / from the cache | -18% (-6% to -30%) / -40% (-25% to -55%) | -9.9% (`one-row`, one wake) / -25% (`vnni2`, one wake) |

**What was wrong in the prediction.** I took the memory behaviour of two interleaved rows to be that of one, and the baseline from PERF-140's other build. The compute part was about right (single-thread gains of 14% to 21% against 20%).

The rule written beforehand: a plan is adopted if its checks pass, it is at least **5%** faster than `one-row` with two wakes from memory with 4 threads and at least **10%** faster from the cache with 4 threads. **No plan qualifies:** `one-row` with one wake is 9.9% faster from memory but 7.3% from the cache, and every two-row kernel is slower from memory. The default stays the first plan.

## What it means

- **The default does not change yet**, but `one-row` with one wake is a pure gain (same bits, -10% and -7%, nothing worse anywhere), short of the 10% asked for in the cache. If the fifth test finds nothing better, it is proposed as the default by the rule of ADR 0095.
- **For an owner that reads its experts from memory the kernel was not the limit; the memory is.** 3.96 MB in 0.1020 ms is 39 GB/s on four threads. The compute that two rows at a time save (up to a quarter from the cache) only shows when the experts are cache-resident, which a loaded owner with 128 experts of 4 MB is not.
- **For one user the expert asks are about half a token**; a call that is 10% faster is worth about 2% to 3% of the token. This is not measured end to end: that is the test on the ring of sixteen.

## Limits

Authored weights; one CPU family (AMD EPYC 9R14); one token a call; a bench of the expert alone, not of an owner under load (the caches, the other threads and the network share the cores there); the glibc build only. 11 minutes from the request of the stack to verified cleanup (compute, disks and endpoints at most USD0.20); billing not final, not an invoice. The credit gate counted only what cloud had not shown yet (USD85.43 shown, 38.41 not yet taken off, 47.02 against 8.02 needed for an envelope of USD4.01). Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume or stack, temporary role absent).
