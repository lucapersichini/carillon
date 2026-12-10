# With the two rows of a pair a range apart, every two-row kernel is faster from memory too: the expert at 4/5 bits takes 0.086 ms (3.2 times faster than split12) with `vnni2` and one wake, 0.086 with `rows2`, which becomes the default

2026-11-04, fifty-first campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-144](performance-index.md). The fifth test of [ADR 0097](../adr/0097-low-bit-weights-what-is-tested.md): [PERF-143](low-bit-kernel.md) found the two-row kernels 10% to 25% faster from the cache and 34% to 49% slower from memory; the likely cause was two neighbouring rows read alternately inside one 4 KB page. Machine-readable summary: [low-bit-kernel-rows-apart-results.json](low-bit-kernel-rows-apart-results.json); the raw files stay in ignored local storage.

**Update 2026-11-04 ([PERF-145](low-bit-sixteen-nodes.md)): the default this report makes (`rows2` with one wake) was reverted.** The bench here is of one expert on idle nodes with one caller; on the ring of sixteen `rows2+1wake` is 5.5% slower than `one-row+2wakes` for one user and 45% to 50% slower for two to eight users, so the default is `one-row+2wakes` again. The measurements below stand as measurements of the bench.

## What was run

The same bench, kit and plans as PERF-143 (`kernel-bench`, three non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` of AMD EPYC 9R14, the glibc build, the setting `4/5`, one expert of the real shape in a bank of 16 **from memory** and a bank of 1 **from the cache**, 1/2/4 threads, 15 rounds, the median of the three nodes), of the committed tree `24ad065` (the tests of the library, 125, passed on Linux first). One change: the blocked kernels take row `i` and row `i + count / 2` of the 64 rows of a chunk (32 rows, 32 KB for gate and up, apart) instead of two neighbours. The bits do not change: the kernels give the same bits as the one-row one for any range of rows, odd or even (tested on the laptop).

## Result 1: the checks

Every plan gives the same bits as the first for 1 to 4 threads (12 of 12 checks) and every kernel is within 8e-6 of the scalar reference.

## Result 2: the times

Milliseconds a call, median of the three nodes (the nodes agree to within 7%). In brackets, PERF-143's (neighbouring rows) for the memory column of 4 threads:

| Plan | From memory, 1 thread | 2 | 4 | From the cache, 1 thread | 2 | 4 |
|---|---:|---:|---:|---:|---:|---:|
| split12 (reference) | 0.3414 | 0.2764 | 0.2740 | 0.2876 | 0.1696 | 0.1026 |
| `one-row`, two wakes (as PERF-141 to 143) | 0.2710 | 0.1606 | 0.1009 (0.1020) | 0.2352 | 0.1329 | 0.0800 |
| `one-row`, one wake | 0.2713 | 0.1537 | 0.0915 | 0.2345 | 0.1286 | 0.0740 |
| `rows2`, two wakes | 0.2565 | 0.1452 | 0.0914 (0.1516) | 0.1877 | 0.1091 | 0.0678 |
| **`rows2`, one wake** | 0.2550 | 0.1414 | **0.0862** (0.1480) | 0.1877 | 0.1052 | **0.0626** |
| `vnni2`, two wakes | 0.2413 | 0.1386 | 0.0885 (0.1490) | 0.1704 | 0.0998 | 0.0634 |
| `vnni2`, one wake | 0.2406 | 0.1350 | **0.0859** (0.1451) | 0.1708 | 0.0969 | **0.0580** |
| `avx512`, two wakes | 0.2602 | 0.1467 | 0.0933 (0.1395) | 0.1984 | 0.1143 | 0.0706 |
| `avx512`, one wake | 0.2625 | 0.1441 | 0.0897 (0.1366) | 0.1993 | 0.1114 | 0.0657 |

Against `one-row` with two wakes, 4 threads (from memory / from the cache):

| Plan | From memory | From the cache | One thread, from memory / from the cache |
|---|---:|---:|---:|
| `one-row`, one wake | -9.3% | -7.5% | 0% / 0% |
| `rows2`, two wakes | -9.4% | -15.2% | -5.3% / -20.2% |
| **`rows2`, one wake** | **-14.6%** | **-21.8%** | -5.9% / -20.2% |
| `vnni2`, two wakes | -12.3% | -20.8% | -11.0% / -27.6% |
| **`vnni2`, one wake** | **-14.9%** | **-27.5%** | **-11.2% / -27.4%** |
| `avx512`, two wakes | -7.5% | -11.8% | -4.0% / -15.7% |
| `avx512`, one wake | -11.1% | -17.9% | -3.1% / -15.3% |

What the numbers say:

- **Pairing the rows a range apart removes the memory penalty**: `rows2` from memory with 4 threads goes from 0.1516 (neighbours) to 0.0914 ms, `vnni2` from 0.1490 to 0.0885, `avx512` from 0.1395 to 0.0933. Every two-row kernel is now faster than the one-row one from memory as well as from the cache. That fits the explanation (two interleaved streams in one page defeat the prefetchers of the nodes) without proving it.
- **The best plan, `vnni2` with one wake, takes 0.0859 ms from memory (3.19 times faster than split12) and 0.0580 from the cache**, 14.9% and 27.5% less than the first plan. `rows2` with one wake is within 0.4% of it from memory (0.0862) and needs AVX2 only.
- **On one thread (the CPU time of a call, what counts when the owner's cores are the limit)** `vnni2` takes 27% less from the cache and 11% less from memory, `rows2` 20% and 6%.
- **The 512-bit kernel is the slowest of the three**, as on cores that do a 512-bit operation as two halves it should be.

## Against the prediction written first (ADR 0097)

| What | Predicted | Measured |
|---|---|---|
| All plans give the same bits | 97% | **yes** (12 of 12) |
| `rows2`, 4 threads, from memory, two wakes | 0.098 (0.085 to 0.150) | **0.0914** |
| `vnni2`, same | 0.095 (0.085 to 0.150) | **0.0885** |
| `avx512`, same | 0.100 (0.085 to 0.150) | **0.0933** |
| `vnni2` from memory within 3% of the first plan or better | 65% | **yes** (-12.3%) |
| `vnni2`, one wake, 4 threads, from the cache | 0.060 (0.055 to 0.068) | **0.0580** |
| Best plan against the first: from memory / from the cache / one thread from the cache | -18% (-5% to -25%) / -25% (-20% to -30%) / -21% | **-14.9% / -27.5% / -27.4%** |

The page explanation held. The memory gain is smaller than I predicted (the expert is bound by the memory there), the compute gains larger.

**By the rule** written beforehand (checks pass, at least 5% faster from memory and 10% faster from the cache with 4 threads; the fastest from memory; within 2% the plan that needs the least): all six two-row plans qualify. The fastest from memory is `vnni2` with one wake (0.0859); `rows2` with one wake (0.0862) is within 2% and needs less (AVX2 and FMA, which the SIMD path already requires), so **`rows2` with one wake becomes the default of the low-bit expert** (`LowBitPlan::DEFAULT`). `vnni2` stays a laboratory plan (`MESH_LAB_LOWBIT_PLAN=vnni2+1wake`) that the owners can be started with: 3% more from memory and 6% from the cache on nodes that have AVX-512 VNNI.

## What it means

- **The expert at 4/5 bits is now 3.2 times faster than split12 from memory** with the best plan (3.18 with the default), and 1.6 to 1.8 times from the cache. In one user's token, where the expert asks are about half, this is worth about 2% to 4% over PERF-142's 1.278 times; the test on the ring of sixteen measures it.
- **Waking the helpers once and taking two rows a range apart are free**: no change in a bit, no plan slower in any bank.
- **For several users** (the owner's cores the limit) the CPU time of a call is what counts: 20% to 27% less from the cache and 6% to 11% less from memory with one thread.
- **The kernel work stops here.** What is left of an expert call is the memory (3.96 MB in 0.086 ms is 46 GB/s with 4 threads), so the next step is the speed end to end on the ring of sixteen with the 4/5 copy as the only form.

## Limits

Authored weights; one CPU family (AMD EPYC 9R14); one token a call; a bench of the expert alone, not of an owner under load (the caches, the other threads and the network share the cores there); the glibc build only; the explanation of the memory result is an inference from the change. 10.5 minutes from the request of the stack to verified cleanup (compute, disks and endpoints at most USD0.20); billing not final, not an invoice. The credit gate counted only what cloud had not shown yet (USD85.43 shown, 39.09 not yet taken off, 46.34 against 8.02 needed for an envelope of USD4.01). Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume or stack, temporary role absent).
