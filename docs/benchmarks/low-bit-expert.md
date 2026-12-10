# On the nodes' cores a whole expert at 3 bits takes 0.136 ms a call against 0.280 for the 12-bit layout (2.03 times faster), at 4 bits 0.155 (1.77 times); the outputs are the same for any thread count

2026-11-03, forty-seventh campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-140](performance-index.md). The first test of [ADR 0097](../adr/0097-low-bit-weights-what-is-tested.md): how fast a whole expert runs when its weights are kept at 2, 3 or 4 bits, on the nodes' own cores. Authored weights, no model: this says how much time the bytes and the kernel take, not whether the model keeps its quality (that is the second test, on real weights). Machine-readable summary: [low-bit-expert-results.json](low-bit-expert-results.json); the raw files stay in ignored local storage.

## What was run

Three `4 vCPU / 32 GiB (AMD EPYC 9R14)` (AMD EPYC 9R14, 4 vCPUs, AVX-512 present and not used), the same bench on each at the same time: `lowbit-bench` (static musl build of the committed tree `afea1a4`, after the engine's tests on Linux). An expert of the real OLMoE shape (2,048 wide, 1,024 inner) from Gaussian weights of the scale of the trained experts; one token a call; a bank of 16 experts (150 MB, it fits no cache) and a bank of one (read from the cache after the first pass); 1, 2 and 4 threads; 31 rounds, every method in turn forwards and backwards so that a drift reaches all alike; plain BF16, the 12-bit split layout and 2, 3 and 4 bits in the same process. The low-bit expert keeps its weights in groups of 32 with one 16-bit scale and uniform levels (the plainest quantizer, the layout of the neuron-selection copy of [ADR 0082](../adr/0082-neuron-selection-with-a-low-bit-chooser.md)) and computes from the codes with the AVX2 integer dot product that copy already had, the input at 16 bits.

## Result

Milliseconds a call, the median of the three nodes (the nodes agree to within 5%); in brackets, the speed over the split layout:

| Bank of 16 experts | plain | split12 | 2 bits | 3 bits | 4 bits |
|---|---:|---:|---:|---:|---:|
| 1 thread | 0.385 | 0.347 | 0.265 (1.31) | 0.302 (1.15) | 0.284 (1.23) |
| 2 threads | 0.354 | 0.279 | 0.182 (1.53) | 0.199 (1.40) | 0.193 (1.44) |
| **4 threads** | 0.356 | **0.280** | 0.142 (**1.96**) | 0.136 (**2.03**) | 0.155 (**1.77**) |

| Bank of one expert (cached) | plain | split12 | 2 bits | 3 bits | 4 bits |
|---|---:|---:|---:|---:|---:|
| 1 thread | 0.313 | 0.313 | 0.271 (1.16) | 0.293 (1.08) | 0.275 (1.14) |
| 2 threads | 0.228 | 0.221 | 0.172 (1.28) | 0.187 (1.18) | 0.178 (1.24) |
| 4 threads | 0.162 | 0.161 | 0.117 (1.39) | 0.127 (1.28) | 0.120 (1.35) |

Bytes an expert: plain 12.58 MB (16 bits a weight), split12 9.46 MB (12.03 bits), **2 bits 1.97 MB (2.50 bits a weight), 3 bits 3.08 MB (3.92), 4 bits 3.54 MB (4.50)**: 4.8, 3.1 and 2.7 times fewer than the split layout. The scales take 0.5 bit a weight, and three-bit codes fit five groups in a 16-bit lane, which is why 3 bits costs 3.92 and not 3.5.

### Exactness and error

- **The output is the same bit for bit for 1, 2 and 4 threads** in every expert tested on every node (36 of 36 checks: three experts of the bank of 16 and the one of the bank of one, at 2, 3 and 4 bits, on three nodes), and the SIMD kernel is within 1.3e-5 (relative RMS) of the scalar reference.
- The output against the dense BF16 expert, on these Gaussian weights: **relative RMS error 15.3% to 16.3% at 4 bits, 29.2% to 32.3% at 3 bits, 58.7% to 64.3% at 2 bits.** The error of three matrices in a row, with a SiLU between, is about twice that of one matrix. This says how coarse the plain quantizer is with no outliers to hurt it; it does not say what the model loses.

## Against the prediction written first (ADR 0097)

| What | Predicted | Measured |
|---|---|---|
| split12, 4 threads, bank of 16 | 0.28 ms (within 10%) | **0.280** |
| 4 bits | 0.16 (0.11 to 0.24) | **0.155** |
| 3 bits | 0.14 (0.10 to 0.22) | **0.136** |
| 2 bits | 0.12 (0.08 to 0.20) | 0.142 (in the range, above) |
| the three within 25% of each other | 65% | yes (0.136 to 0.155) |
| bank of one, 4 threads, 4 bits | 0.08 (0.05 to 0.14) | 0.120 (in the range, above) |
| thread counts bit-identical; kernel within 1e-3 of the reference | 97%; 95% | **yes; 1.3e-5** |
| error against the dense expert, 4 / 3 / 2 bits | 8% (5 to 13) / 17% (11 to 27) / 35% (22 to 60) | **15.3 to 16.3 / 29.2 to 32.3 / 58.7 to 64.3**: above the ranges (2 bits at the edge) |
| 3 bits at least 1.5 times faster than split12 | 80% | **yes, 2.03** |
| 4 bits at least 1.5 times faster | 75% | **yes, 1.77** |

The rule: 3 or 4 bits at least 1.5 times faster than split12 at 4 threads with the bank of 16, and the thread counts agreeing bit by bit: **met. The second test, the quality on real weights, is next.** The error prediction was wrong by a factor of two: I counted the error of one matrix and the expert has three.

## What it means

- **The bytes help, as predicted, and only where the node reads from memory with all its cores.** At 4 threads and the bank of 16 (what an owner does) an expert call takes half the time. With one thread, or with the expert in the cache, it gains 8% to 39%: there the kernel and the waking of the helpers set the time, not the bytes. The floor of the plain kernel is about 0.27 to 0.30 ms of one core for 6.3 million weights (about 21 to 23 weights a nanosecond); 4 threads and two wakes per call take it to 0.12.
- **The kernel has room.** At 3 bits the memory alone would allow 0.09 ms at the 33 GB/s of PERF-136 and the call takes 0.136; the cached bank at 4 threads takes 0.12. An AVX-512 integer path (the nodes have it) and one wake for the two phases are the two levers on the compute side. Neither is built.
- **The model of the queue** (`mesh-queue-sim.py`, which is pessimistic at eight users: 0.27 of one user's speed against 0.42 measured) gives, if the service of every ask halves: one user 47.4 to 66.3 tokens a second (+40%), eight users 12.7 to 22.7 (+79%). The expert asks halve (0.49) and the attention rows and the head are still BF16, so this is an upper guide; the end-to-end test measures it.
- **2 bits does not look better than 3**: 0.142 against 0.136 with half a bit fewer, because the kernel and not the bytes is the limit at this point. With a quantizer that loses more at 2 bits, the choice is 3 or 4.

## Limits

Authored Gaussian weights of the scale of the trained experts (no outliers); one CPU family; one token a call; the expert alone, not an owner under load, no attention rows or head; the plainest quantizer; 31 rounds, one launch of three nodes. One launch, 12.6 minutes from the request of the stack to verified cleanup: compute, disks and endpoints at most USD0.21, billing not final, not an invoice. The credit gate counted only what cloud had not shown yet (USD93.97 shown, 47.50 not yet taken off, 46.47 against 8.02 needed for an envelope of USD4.01). Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume or stack, temporary role absent).
