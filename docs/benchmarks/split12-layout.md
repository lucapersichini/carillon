# The fixed 12-bit split layout against BF16 inline, on real experts and the cloud CPU

2026-10-31, twelfth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-102](performance-index.md). [ADR 0068](../adr/0068-lossless-weight-representation-limits.md) left one lossless
form worth testing, a fixed 12-bit layout whose decode is a byte shuffle, and set its gate: bit-identical to BF16
inline, not slower when the weights come from memory with one, two and four threads, escapes off the hot path. This
campaign builds the layout and its AVX2 kernel and runs the gate. Decision:
[ADR 0069](../adr/0069-resident-split12-layout.md). Machine-readable summary:
[split12-results.json](split12-results.json); raw files stay in ignored local storage. No inference ran.

## What was built

The layout is derived from the original BF16 words; nothing about the checkpoint, its SHA-256 or the wire format
changes. A row is cut into tiles of 32 weights (the four 8-lane accumulators of the production BF16 kernel). Per tile:

| Part | Size | Content |
|---|---:|---|
| byte plane | 32 bytes | one byte per weight, in the order the decoder emits vectors in |
| nibble plane | 16 bytes | 4 bits per weight: index of one of the 15 most frequent values of the indexed field of this matrix, 15 = not in the table |
| escape list | 4 bytes per escaped weight | column and original word of a weight outside the table, per row, outside the tile stream |

That is 12 bits per weight plus the escapes. Two ways to cut the 16-bit word were built and measured:

* **`split12-sign-mantissa`**: byte plane = sign and mantissa as stored, nibble = index of the 8-bit exponent. Decode:
  two table lookups (upper seven exponent bits, exponent LSB), two masks and two merges.
* **`split12-high-byte`**: byte plane = low byte of the word (exponent LSB and mantissa), nibble = index of the high
  byte (sign and upper seven exponent bits). Decode: one table lookup and no mask-and-merge.

Decode of a tile is a broadcast of the 16 nibble bytes, a per-half variable shift and mask (low nibbles for the first
half of the tile, high nibbles for the second), one 256-bit byte shuffle on a 16-entry table, byte and word unpacks
that put the high byte and the low byte in the top half of each 32-bit lane, and four fused multiply-adds into the same
accumulators as the production kernel. The weights inside a tile are stored in the order those unpacks produce, so
no cross-lane permutation is needed. A tile with an escaped weight is decoded the same way and the original words are
put back in registers before the multiply-adds; the loop over clean tiles has no test for escapes. Result bits equal
the production BF16 kernel's (same accumulators, same order, same reduction), which is checked three ways: unit tests
over every finite BF16 word and over escape rates from 0 to 100%, the bench's comparison of every row of every matrix
of every method, and the bench's comparison against `Bf16Tensor::project_threads` of the engine.

Bench: example `split12-bench` (`--checkpoint DIR` reads real experts), static musl binary, kit revision `67b48e3`
(a laboratory copy of the layout and kernel in `examples/stack_support/split12.rs`, with both cuts; the high-byte cut was
then moved into the engine, `mesh-engine/src/bf16/split12.rs`, and the bench now times the engine's own projection),
10 rounds in which every method runs twice in alternating order (20 windows per method, each streaming about 600MB of
weights), median reported. Threads
split every matrix by row ranges as the production projection does, all released together at a barrier. One expert is
gate, up and down (2048 x 1024, 12.58MB of BF16 weights); the bank is the number of experts cycled through.

## Result 1: the escapes of the real weights

The census (`weight-census`, now also counting escapes per tensor, with the table chosen per tensor) over all 3,219 BF16
tensors, escaped weights per weight and tiles of 32 with at least one escape per tile:

| Kind | Share of weights | Escapes, sign-mantissa | Escapes, high byte | Tiles with an escape, sign-mantissa | Tiles with an escape, high byte |
|---|---:|---:|---:|---:|---:|
| expert gate | 31.04% | 0.0213% | 0.0257% | 0.64% | 0.76% |
| expert up | 31.04% | 0.0202% | 0.0264% | 0.60% | 0.79% |
| expert down | 31.04% | 0.0204% | 0.0263% | 0.64% | 0.83% |
| attention o | 0.97% | 0.0268% | 0.0326% | 0.81% | 0.99% |
| attention v | 0.97% | 0.0222% | 0.0273% | 0.71% | 0.87% |
| vocabulary head | 1.49% | 0.0299% | 0.0366% | 0.95% | 1.16% |
| router | 0.03% | 0.0591% | 0.0894% | 1.87% | 2.82% |
| embedding | 1.49% | 0.2866% | 0.3946% | 4.96% | 6.04% |
| attention q | 0.97% | 0.8079% | 1.0965% | 7.75% | 10.76% |
| attention k | 0.97% | 0.5253% | 0.7772% | 7.93% | 11.69% |
| **all** | 100% | 0.0374% | 0.0496% | 0.84% | 1.09% |

The high-byte cut escapes 20-31% more weights than the exponent cut in the experts, `o`, `v` and the head (a
sign/upper-exponent pair has more values than an exponent has) but still only 0.76-1.16% of their tiles hold an escape.
Attention `q` and `k` have a heavier tail of exponents (8-12% of their tiles, depending on the cut) and the embedding
5-6%.

## Result 2: real experts on the cloud CPU

The Xeon Platinum 8375C node (4 vCPU = 2 cores with two threads each, 2.5MiB L2 for the two cores, 54MiB L3), experts 0
to 15 of layers 3 and 12 of the original checkpoint. Milliseconds per pass over the bank (the three projections of every
expert of the bank); the figure after each layout is its time against BF16 inline.

| Bank | Threads | BF16 inline | split12-sign-mantissa | split12-high-byte |
|---|---:|---:|---:|---:|
| 16 experts, 201MB (memory), layer 3 | 1 | 16.72 | 11.47 (-31.4%) | **11.03 (-34.0%)** |
| | 2 | 8.76 | 5.99 (-31.6%) | **5.75 (-34.4%)** |
| | 4 | 6.35 | 4.61 (-27.4%) | **4.41 (-30.5%)** |
| 16 experts, 201MB (memory), layer 12 | 1 | 16.83 | 11.49 (-31.8%) | **11.07 (-34.3%)** |
| | 2 | 8.80 | 5.98 (-32.0%) | **5.80 (-34.1%)** |
| | 4 | 6.39 | 4.60 (-28.1%) | **4.41 (-31.1%)** |
| 1 expert, 12.6MB (L3), layer 3 | 1 | 0.507 | 0.437 (-13.8%) | **0.384 (-24.4%)** |
| | 2 | 0.279 | 0.223 (-20.1%) | **0.200 (-28.4%)** |
| | 4 | 0.223 | 0.218 (-2.1%) | **0.190 (-14.9%)** |
| 1 expert, 12.6MB (L3), layer 12 | 1 | 0.494 | 0.434 (-12.0%) | **0.361 (-26.9%)** |
| | 2 | 0.275 | 0.221 (-19.5%) | **0.190 (-30.7%)** |
| | 4 | 0.218 | 0.218 (-0.1%) | **0.189 (-13.6%)** |

BF16 inline streams 12.0GB/s of weights from memory with one thread, 23.0 with two and 31.5-31.7 with four. The
high-byte layout reads 24.8% fewer bytes and finishes the pass in 34% less time with one and two threads, 30-31% less with
four: it moves the same weights at 18.2, 35.0 and 45.6GB/s equivalent. Both layouts are bit-identical to BF16 inline in
every comparison. In the L3-resident case the sign-mantissa layout is only level with BF16 at four threads (the decode
of two lookups plus merges is then the limit), the high-byte layout stays about 14% ahead. A 0.8MB expert that fits the
L2 cache (authored weights, `--hidden 64`, passes of 10-34 microseconds, so four threads are noisy): high-byte -10% at
one thread and about -10% at two and four, sign-mantissa +5% to +22%.

Authored weights with the real escape rate give the same picture (bank 16, one thread: BF16 inline 16.9ms, high-byte
11.3ms, -33%; with 0.039% of the weights escaped against 0.019% the pass costs 3.6% more), and with a deliberately heavy tail (0.86% of
the weights escaped, 24% of the tiles, more than any real expert) the high-byte layout is 4-7% slower than BF16 from
memory and 52-58% slower from cache, the sign-mantissa 10-14% and 61-72% slower. So escaped tiles cost: a layout is
worth using only on matrices whose escaped-tile rate is low, and the real experts, `o`, `v` and the head are well below
that point.

## Result 3: the same bench on the Windows laptop (indicative)

Nothing in the layout or the kernel depends on the operating system: the AVX2/FMA path is chosen by runtime CPU
detection, and the unit tests, clippy and the bench run on Windows 11 as well as on Linux (the cloud nodes and the static
binaries are Linux because the owned cloud is). The same bench on the development laptop (Windows 11, Core i7-1355U, 12
logical CPUs), authored weights, 201MB bank from memory, final code, 6 rounds. The laptop was running other work (40-48%
CPU use by other processes while measuring), so the figures are noisy and indicative only; the cloud node is the
measurement.

| Weights | Threads | BF16 inline | split12-sign-mantissa | split12-high-byte |
|---|---:|---:|---:|---:|
| normal, no tail | 1 / 2 / 4 | 15.8 / 10.8 / 8.7 ms | -17.8% / -12.1% / -10.7% | **-27.7% / -16.4% / -23.6%** |
| 0.04% escapes (real rate) | 1 / 2 / 4 | 16.7 / 12.8 / 10.7 ms | -7.2% / -22.1% / -6.3% | **-24.1% / -31.3% / -17.7%** |
| same, laptop busier (10 rounds) | 1 / 2 | 27.4 / 20.7 ms | +14.2% / +10.5% | **-7.8% / -8.3%** |
| heavy tail, 24% of tiles escaped | 1 / 2 / 4 | 23.6 / 18.9 / 15.0 ms | +105% / +73% / +51% | +91% / +59% / +42% |

Bit-identical in every run. The direction is that of the cloud for the high-byte layout (faster with a low escape rate,
more or less depending on the load of the machine) and the sign-mantissa layout is the less reliable one. The heavy-tail
penalty is much larger here than on the Xeon (+4-7%), so on this CPU the escape limit for adopting the layout matters more
and the limit chosen in ADR 0069 should be checked on it when the layout is integrated. A quiet Windows measurement of
the integrated layout on the business-pilot PCs is still to be made.

## What this says

- The ADR 0068 gate holds for the high-byte layout: (a) bit-identical; (b) not slower but 30-34% faster from memory at one,
  two and four threads on real experts of two layers, and 14-31% faster from L3 and 9-11% from L2; (c) the escapes of
  the real experts touch 0.8% of the tiles and the clean loop has no escape test.
- It is a capacity gain and a speed gain at once: 24.8% fewer resident bytes for every matrix it is applied to (3.32GB
  of 13.84GB for experts, `o`, `v` and the head, 96.5% of the weights) and fewer bytes to stream per token. The expected
  gain per token is smaller than the kernel gain because a token also spends time in attention, the router, the wire and
  the dense side; it is not estimated here.
- The sign-mantissa cut is slower in every regime and is dropped. The earlier exponent-packed layout of PERF-080/101
  (+26-35% from memory) was slow because of its decode, not because of the idea of packing.

## Limits

One cloud node and one cloud CPU family (Ice Lake Xeon on Linux, AVX2 kernel; AVX-512 not used); the Windows laptop run
is indicative (loaded machine, authored weights, no real experts); kernel only, not end to end; four threads on two physical cores; escapes measured on one
model (the census covers every tensor of it, the timing two layers); the layout needs rows of whole 32-weight tiles
(every matrix of this model but the norm vectors) and a CPU with AVX2 and FMA, and this campaign did not test CPUs
without them; only matrices with a low escaped-tile rate are suitable. Compile cost of the layout and a load-time
measurement are not included. The free-credits ceiling was checked before launch (USD132.32 remaining, gate
USD119.50 with eleven campaigns reserved); the campaign ran 17.5 minutes from role creation to verified cleanup
(compute upper bound about USD0.07 plus storage); billing is not final and this is not an invoice. Cleanup verified: no
instance, no volume, no stack, temporary role deleted.
