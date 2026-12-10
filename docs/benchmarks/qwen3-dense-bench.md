# On three nodes the attention matrices of Qwen3 as 4/5 copies are read in 22 ms a token with two threads and 18 with four, against 30.9 ms today; the attention against the context costs 58 ms a step at 512 tokens and 490 at 4,000

2026-11-07, three non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (AMD EPYC 9R14, 4 vCPU, 32 GiB, AVX-512), no model, 13 minutes from launch (08:38 UTC) to verified cleanup (08:51). The two local measurements of the day (`dense-lowbit.md`, `context-cost.md`) could not say what a node does; this is the node. Machine-readable summary: [qwen3-dense-bench-results.json](qwen3-dense-bench-results.json). Each node ran `dense-lowbit-bench` and then `context-bench`, the same glibc binaries (one per example) on all three; **the three nodes agree within 5 per cent on the dense bench and on the context bench except one node, 27 and 47 per cent slower at 1,024 and 2,048 tokens**.

## The dense matrices (one token through q, k, v and o of 48 layers)

One layer's four matrices (37.7 MB of BF16 words; the 4/5 copy is 12.1 MB, 0.320; all at 4 bits 10.6 MB), a bank of 12 layers cycled so that nothing stays in a cache, median of the three nodes:

| Threads | BF16 words | 4/5 copy | 4 bits | BF16 read | 4/5 copy read |
|---:|---:|---:|---:|---:|---:|
| 1 | 52.6 ms | 37.1 ms | 35.9 ms | 34.5 GB/s | 15.6 GB/s |
| 2 | 39.6 ms | **22.1 ms** | 21.3 ms | 45.7 GB/s | 26.2 GB/s |
| 4 | 38.6 ms | **17.9 ms** | 16.0 ms | 47.0 GB/s | 32.4 GB/s |

- **The node reads BF16 at about 47 GB/s and two threads already reach 46 of it**; four threads add nothing to the words. **The copy is not bandwidth-bound**: it reads 26 to 32 GB/s and gains from the threads (37.1, 22.1, 17.9 ms), so it is the kernel's arithmetic that limits it, and the copy is **1.8 to 2.2 times faster than the words** (1.4 with one thread).
- Today a decode step asks the query, key and value rows from eight owners (11.9 ms) and reads the output matrix on the session peer (19.0 ms): **30.9 ms**. Reading all four BF16 matrices on the session peer would take 39.6 ms (the asks are worth their messages); **the 4/5 copy of all four would take 22.1 ms with two threads, the number the session peer's dense kernel uses by default, and 17.9 with four**.
- The saving is therefore **8.8 ms a token with two threads and 13.0 with four** (a decode step of 58.7 ms to 49.9 or 45.7; the token of 63.1 ms, 15.8 tokens a second, to about 54.3 or 50.1: **18.4 or 20.0 tokens a second**, +17 and +27 per cent), with the prompt step unchanged. The estimate before the run, from the experts' kernel, was 4 and 17 ms: the kernel does 41 and 51 million weights a millisecond on this matrix shape (two and four threads), not 68.

## The attention against the context (the attention of 48 layers, one decode step)

| Context | Cache, 48 layers | Attention a decode step | Nodes' range | A chunk of 64 prompt tokens at that depth (48 layers) |
|---:|---:|---:|---:|---:|
| 21 | 10 MB | 4.3 ms | 4.3 to 4.5 | 0.04 s |
| 512 | 107 MB | **58 ms** | 57 to 66 | 3.2 s |
| 1,024 | 208 MB | 116 ms | 115 to 146 | 6.6 s |
| 2,048 | 409 MB | 234 ms | 232 to 342 | 13.3 s |
| 3,072 | 610 MB | 362 ms | 362 to 372 | 20.5 s |
| 4,000 | 793 MB | **492 ms** | 476 to 493 | (the last chunk is half a chunk) |

This is the laptop's growth at about half its size for long contexts (the laptop: 1,000 ms at 4,000): **the attention is the whole of today's decode step (58.7 ms) at 512 tokens, and 8 times it at 4,000**. A prompt of 1,000 tokens takes about 50 seconds of attention, one of 4,000 about 13 minutes (extrapolated from the chunks).

## What it means for the speed

- **The dense matrices as copies are worth 17 to 27 per cent, not more**: 15.8 to 18.4 tokens a second with two threads, 20.0 with four. Their quality was only checked on layer 0 (q and k at 4 bits with v and o at 5 cost the layer about what the experts' copy does) and the quality of the experts' copy on Qwen3 is unmeasured.
- **A stack of every lever I named gives 21 to 28 tokens a second, and only the optimistic end reaches 25.** The pieces: 9 to 13 ms for the dense copy (measured here), 3 to 8 for the cost of the asks (not measured), 1 to 2 for 3 bits in the experts' gate and up, 2 to 4 for the small phases (router, scores): 15 to 27 ms off the token of 63.1, so **36 to 48 ms, 21 to 28 tokens a second**. With only the two pieces that have a number behind them, the dense copy and the 3-bit gate and up (10 to 15 ms), a token is 48 to 53 ms: **19 to 21 tokens a second**. Each piece has its own work and its own risk to the quality.
- The attention against the context does not change the speed at the short contexts of every measurement of this ADR; at 500 tokens it doubles the step.

## Limits

Three nodes of one type, one run, a bank of random weights (the time does not depend on their values), the benches' own kernels (the dense copy is not in the session peer and the product's dense kernel with its two threads was not run: the BF16 column is the BF16 kernel the engine uses, `project_threads`), one layer's matrices cycled through twelve layers, nothing scored. About USD0.2 of compute; 13 minutes; the credit gate's reserve counts it as USD1.43.
