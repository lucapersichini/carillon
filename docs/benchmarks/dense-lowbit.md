# Qwen3's attention matrices as low-bit copies: q and k at 4 bits with v and o at 5 cost a layer about what the experts' 4/5 copy costs; the kernel is 1.7 to 2.0 times faster than the BF16 words on this laptop, which cannot say what a node does

2026-11-07, local, not a cloud measurement. Asked by the owner ("20 tokens a second are not acceptable; what would the dense matrices do"): a decode step of 58.7 ms spends 30.9 on the attention matrices (the output projection 19.0 on the session peer, the query, key and value rows 11.9 asked from eight owners); a low-bit copy of them, held on the session peer, would read a third of the bytes and drop the asks of the rows. Two things were measured before anything is built. Development only; nothing in the engine uses what was added (`LowBitMatrix`, two examples).

## What was run

1. `crates/mesh-model/examples/qwen3-layer-lowbit.rs`: layer 0 of the **real** Qwen3-30B-A3B (the 475 MB the owner approved on 2026-11-05: the attention, norms, router and the 45 experts that 12 tokens of a real sentence route to) through the engine's `DecoderLayer`, exact, then with the four attention matrices replaced (one at a time or together) by the weights a low-bit copy stands for, and with the experts at `4/5` (ADR 0097, the plain fit). The error is read on what the layer adds to the residual stream, which is the part the weights decide, and on the router's choice of experts after the attention.
2. `crates/mesh-engine/examples/dense-lowbit-bench.rs`: one layer's four matrices (q 4096 x 2048, k and v 512 x 2048, o 2048 x 4096; 37.7 MB of BF16 words) as BF16 words and as low-bit copies on the experts' kernels, a bank of 12 layers cycled so that nothing stays in the caches, one token through each, on 1, 2 and 4 threads (laptop, Intel Core i7-1355U under WSL2).

## Precision on real weights (layer 0, 12 tokens)

The weights themselves, rms of the difference over rms of the weights: the experts read (45 of them) gate 4 bits 0.095, up 4 bits 0.092, down 5 bits 0.047; attention q 4 bits 0.121, k 0.108, v 0.113, o at 5 bits 0.048 (3 bits 0.19 to 0.25, 5 bits 0.054 to 0.060).

| Attention weights replaced | Error of the attention branch | The same 8 experts chosen (of 12 tokens) | Error of the whole layer |
|---|---:|---:|---:|
| q at 4 bits only | 0.0079 | 12 | 0.0052 |
| k at 4 bits only | 0.0081 | 12 | 0.0054 |
| **v at 4 bits only** | **0.0504** | 10 | (an expert not read) |
| o at 5 bits only | 0.0201 | 12 | 0.0106 |
| q, k, v at 4 and o at 5 (the 4/5 setting) | 0.0611 | 11 | (an expert not read) |
| all four at 4 bits | 0.0787 | 11 | (an expert not read) |
| all four at 5 bits | 0.0386 | 11 | 0.0226 |
| **q, k at 4 and v, o at 5** | **0.0377** | **12** | **0.0219** |
| q, k at 3 and v, o at 5 | 0.0412 | 11 | 0.0255 |
| q, k at 3 only | 0.0200 | 12 | 0.0137 |
| all four at 3 bits | 0.1423 | 8 | |
| *the experts at 4/5, attention exact* | | | *0.0276* |

(The whole layer can only be computed where the router chose experts that the oracle read; where it chose another one the cell is empty, which is itself the effect of the change: v at 4 bits moves one expert of a token.)

**The value matrix is the delicate one**: v at 4 bits alone costs the attention branch 5.0 per cent, against 0.8 for q or k (their errors go through a softmax, v's goes straight to the output); o at 5 bits costs 2.0. **q and k at 4 bits with v and o at 5 is the least costly mix of the same size** (3.8 per cent of the branch, 2.2 of the layer, the same experts for all 12 tokens) and costs the layer about what the experts' copy does (2.8 per cent). Together the two would be a few per cent of what layer 0 adds.

## Speed on this laptop

Bytes a layer: BF16 37.7 MB, the 4/5 copy 12.1 MB (0.320), all at 4 bits 10.6 MB (0.281). One layer's four matrices, median of 20 passes:

| Threads | BF16 | 4/5 copy | 4 bits | the 48 layers of a token: BF16 / 4/5 | BF16 read, GB/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.12 ms | 1.84 ms | 1.79 ms | 150 / 88 ms | 12.1 |
| 2 | 4.00 ms | 1.63 ms | 1.73 ms | 192 / 78 ms | 9.4 |
| 4 | 3.19 ms | 1.59 ms | 1.59 ms | 153 / 76 ms | 11.9 |

The copy is **1.7 to 2.0 times faster** than the BF16 words here. This machine reads BF16 at about 12 GB/s and **no thread count helps either form**, so it is a poor stand-in for a node (the nodes read the output matrix at 44 GB/s with two threads).

## What it means

- **The precision does not rule the dense copy out**: the mix above costs a layer about what the experts' 4/5 copy costs, and the experts' copy cost OLMoE +0.0027 nats. Layer 0 and 12 tokens are a signal, not a score: errors compound over 48 layers, the first layer's attention is not typical, and the quality of the experts' copy on **Qwen3** was not measured either (both scores were lost, ADR 0098 step 6). A score of the text would decide.
- **The speed on the nodes is not known and depends on the threads.** The experts' kernel did about 68 million weights a millisecond with four threads on a node (PERF-140: 0.086 to 0.10 ms for an OLMoE expert of 6.3 M weights): 18.9 M weights a layer would take about 0.28 ms, **13 ms a token with four threads and 27 ms with the two the session peer's dense kernel uses by default, against 30.9 ms today**. The saving is 17 ms (a decode step of 58.7 to 41, 15.8 to about 22 tokens a second) with four threads and about 4 with two. Whether the session peer can use four threads while its owner waits, and what the node reads at, is a measurement of one node, not of a ring.
- It is a **mix of estimates**: the 68 million a millisecond is another model's expert on the same kernel, and the laptop's 1.7 to 2.0 times says only that the kernel is not slower than the words here.

## Limits

One laptop, one run of each measurement (the speed is a median of 20 passes), no node, one layer and 12 tokens of precision, the input of the low-bit product (16 bits) not included in the layer's error (the product is checked against the dequantized weights to 2e-3 by a test), nothing scored. The engine's code does not use any of it.

**Update 2026-11-07, on three nodes** ([qwen3-dense-bench.md](qwen3-dense-bench.md)): the estimate above (13 ms with four threads, 27 with two, a saving of 17 and 4 ms) is replaced by the measure: **17.9 ms with four threads and 22.1 with two, a saving of 13.0 and 8.8 ms** (the node reads BF16 at 47 GB/s; the copy is 1.8 to 2.2 times faster than the words and limited by its arithmetic, not by the bandwidth), so 18.4 tokens a second with two threads and 20.0 with four.
