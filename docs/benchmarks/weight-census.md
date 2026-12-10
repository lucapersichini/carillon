# What the real BF16 weights allow: entropy, repeats and the kernel rate on the cloud CPU

2026-10-31, eleventh campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-101](performance-index.md). The owner asked whether the model could be read, and written, in a more compact
form: give every distinct value an identifier and avoid reading what is equal. The multiplication side of that idea was
measured and rejected earlier ([ADR 0055](../adr/0055-real-weight-reuse-census-decision.md),
[ADR 0057](../adr/0057-reject-current-scalar-group-kernel.md), PERF-078/079); this campaign measures the data itself
and the speed at which the cloud CPU can consume it. Decision: [ADR 0068](../adr/0068-lossless-weight-representation-limits.md).
Machine-readable summary: [weight-census-results.json](weight-census-results.json); raw files stay in ignored local
storage. No inference ran.

## What was run

One non-interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` node (4 vCPU, 32GiB, Intel Xeon Platinum 8375C), the original BF16 OLMoE checkpoint copied
from the owned bucket onto the node with the same size and SHA-256 verification as the other campaigns, three static
binaries built from kit revision `4d3fd91`:

| Program | What it measures |
|---|---|
| `weight-census` | Every BF16 tensor of the checkpoint: 3,219 tensors, 6,919,161,856 weights (13.838GB), four threads, 49.6 seconds. Per kind of tensor: entropy of the 16-bit value, entropy and Huffman size of the exponent, the 15 most frequent exponents, zeros, repeats, the cost of a per-row dictionary with indices, and the entropy of the exponent given the previous weight and given the column |
| `bf16-kernel-bench` | One thread of the AVX2/FMA BF16 kernel and of the portable fallback on 0.5MiB, 8MiB, 128MiB and 512MiB matrices, 12 windows each, plus the instruction sets the node reports |
| `lossless-reuse-bench` | The fixed sweep of PERF-080 and a new `--dram` case (sixteen 12.6MB experts co-resident, 201MB of BF16 weights per pass over the bank, far beyond the 54MiB L3 cache) comparing BF16 inline against the exponent-packed lossless layout |

## Result 1: what the values contain

Bits per weight, original BF16 = 16. Each entropy is that of the whole kind pooled over its tensors; coding every
tensor with its own table instead lowers the expert, embedding and head figures by at most 0.007 bits and the attention
and router ones by 0.03-0.22 bits (each layer has its own scale), which is under 2% of the weights. "Huffman + 8" is a
Huffman code of the 8-bit exponent plus the 8 bits of sign and mantissa stored as they are. The 65 norm vectors (0.002%
of the weights) are left out of the table.

| Kind | Share of weights | Distinct 16-bit values | Entropy of the value | Entropy of the exponent | Huffman + 8 | Exponent outside the 15 most frequent | Per-row dictionary + indices |
|---|---:|---:|---:|---:|---:|---:|---:|
| expert gate | 31.04% | 10,589 | 10.498 | 2.574 | 10.615 | 0.022% | 18.625 |
| expert up | 31.04% | 10,431 | 10.482 | 2.560 | 10.598 | 0.022% | 18.664 |
| expert down | 31.04% | 10,610 | 10.481 | 2.559 | 10.596 | 0.022% | 20.798 |
| attention q | 0.97% | 27,483 | 11.199 | 3.259 | 11.291 | 0.909% | 18.792 |
| attention k | 0.97% | 7,158 | 11.179 | 3.235 | 11.274 | 0.736% | 18.784 |
| attention v | 0.97% | 5,537 | 10.562 | 2.633 | 10.667 | 0.022% | 18.941 |
| attention o | 0.97% | 5,796 | 10.590 | 2.659 | 10.692 | 0.027% | 19.025 |
| embedding | 1.49% | 8,943 | 10.589 | 2.661 | 10.695 | 0.287% | 18.757 |
| vocabulary head | 1.49% | 5,863 | 10.499 | 2.573 | 10.625 | 0.030% | 18.684 |
| router | 0.03% | 4,565 | 10.695 | 2.755 | 10.802 | 0.060% | 19.276 |
| **all** | 100% | 28,258 | **10.523** | **2.598** | **10.634** | 0.052% | **19.325** |

What follows from the table:

- **Only the exponent is compressible.** Sign and mantissa given the exponent still carry 7.92 bits of the 8 they
  occupy (7.92-7.95 in every kind but the norm vectors). The exponent carries 2.6 bits of its 8, and 15 values cover 99.95% of the weights
  (99.09% in attention q, 99.26% in k).
- **Context does not help.** The exponent given the previous weight of the row costs 2.589 bits against 2.598 pooled,
  and given its column 2.559 (per-tensor plug-in estimate, optimistic for small tensors; it is lower only for attention
  q and k, 2.96 and 3.03 against 3.26 and 3.24, on 1.9% of the weights). Over all weights the value entropy per tensor
  (10.494) is the pooled one (10.523) within 0.03 bits. There is no row or column structure beyond the distribution of
  the values.
- **Repeats exist but cannot be used.** No weight is zero. Half of the values of a 2048-wide row are distinct (0.50-0.51;
  0.675 for the 1024-wide `down_proj` rows), the most frequent value is 0.18% of all weights and only 0.1% of the
  weights equal their predecessor. Saying which positions share a value costs about 10-11 bits per weight for the index
  plus the dictionary: 19.3 bits against the 16 it replaces, 20.8% worse than BF16 (30% worse in `down_proj`). The values repeat
  because the weights are draws from about ten thousand distinct codes per kind (28,258 over the whole model), not because the matrix is structured, so "do not read what is
  equal" has to pay for knowing what is equal and loses.
- **The ceiling is a third of the bytes.** Ideal coding of each value on its own frequency: 10.52 bits, 34.2% fewer
  bytes (13.84GB to 9.10GB). Huffman exponent plus 8 raw bits: 10.63 bits, 33.5% fewer (9.19GB). A fixed 12-bit layout
  (4-bit index of the 15 frequent exponents with an escape, 8 bits of sign and mantissa): 12 bits, 25% fewer
  (10.38GB). All three are lossless. Anything beyond them would have to model the mantissa, which is noise at 7.9 bits.

## Result 2: the cloud CPU and its kernel

The node reports AVX2, FMA, F16C, BMI2 and AVX-512 (F, DQ, CD, BW, VL, IFMA, VBMI, VBMI2, VNNI, BITALG, VPOPCNTDQ), plus
GFNI and VAES. It reports **no AVX512_BF16, no AMX and no AVX-VNNI**. Caches: 96KiB L1d and 2.5MiB L2 for the two cores, 54MiB
shared L3.

One thread, median of 12 windows (best in brackets), GB of BF16 weights per second:

| Matrix | AVX2/FMA kernel | Portable fallback |
|---|---:|---:|
| 0.5MiB (L2) | 25.74 (25.89) | 0.55 |
| 8MiB (L3) | 23.90 (24.62) | 0.55 |
| 128MiB (memory) | 11.85 (11.95) | 0.55 |
| 512MiB (memory) | 12.90 (13.09) | 0.55 |

The hand-written kernel is 47 times faster than the portable one in cache and 22-23 times from memory, and from memory
it reaches half of its cache rate (the development laptop of PERF-100 showed the same shape: 26.2 and 13.9GB/s). The
cloud expert rate measured earlier with real experts (11.7GB/s with one thread, 19 with two, 23 with four) is this
12-13GB/s single-thread figure scaling with threads until it nears the memory limit of a 4-vCPU slice. So the AVX2
kernel is not the limit when data comes from memory and a wider vector unit, which this CPU has, would only raise the
cache-resident ceiling. This is again an inference from the shape of the rates, not a measurement of an AVX-512 kernel,
which does not exist here.

## Result 3: lossless packing against BF16 inline on the cloud CPU

One thread, 2048 x 1024 gate/up/down expert (12.58MB of BF16 weights), median per call over 12 windows, ms. Weights
are the broad BF16 fixture of PERF-080. The bank is the number of experts cycled through, so that bank 1 stays in cache
and bank 16 (201MB) does not.

| Bank | F32 dense (faer) | BF16 inline | Exponent-packed (lossless, -24.1% bytes) | Packed against inline |
|---:|---:|---:|---:|---:|
| 1 (cache) | 0.832 | 0.783 (0.489-0.843) | 1.312 (1.224-1.339) | +67.6% |
| 4 (50MB of BF16) | 1.739 | 1.084 (1.040-1.167) | 1.364 (1.346-1.387) | +25.8% |
| 16 (201MB, `--dram`) | 1.774 | 1.036 (0.956-1.061) | 1.393 (1.360-1.418) | +34.5% |

BF16 inline streams 12.1GB/s at bank 16 and the F32 forms 14.2-14.5GB/s, so even BF16 inline is not purely
memory-bound on one thread. Bank 4 sits at the edge of the shared L3 (50MB of BF16, 100MB of F32) and already behaves
like memory. Leaving the cache costs BF16 inline 32-38% but the packed layout only 4-6%: the packed
kernel is limited by decoding, which hides the memory stalls. Its decode would have to cost about a quarter less to
match BF16 inline on one thread, and it would then still hold 24% fewer bytes. The development laptop gave +61% for the
same pair in its `--dram` run (1.334 against 0.827ms). Both lossless layouts are bit-identical to the F32 control in all 144 comparisons.

The harness exits with code 1 as in every earlier run: on this fixture, with 2048-wide sums, every method that adds in
another order (including faer and the F32 control, up to 2.7-3.0 times the tolerance against the serial reference and
1.03-1.13 against the f64 oracle) exceeds the tolerance on some inputs. It is a property of the fixture and of the
summation order, shared by the control, not of the storage.

## What this says about the owner's idea

- Deduplicating what is equal, at the level of multiplications, reads or writes, does not pay on these weights: the
  repeats are coincidences of draws from about ten thousand codes (Result 1), and the pointer that tells which code to use costs
  more than the code.
- What the weights do allow is a lossless layout about a quarter to a third smaller, because only the exponent is
  skewed. A 12-bit layout saves 25% of the memory of every peer (13.84GB to 10.38GB for this model, 3.46GB) and, once
  memory bandwidth is the limit, the same share of the bytes read per token. This is the lever for the project goal of
  capacity beyond one participant, and it is independent of speed.
- Whether it also saves time depends on a decode that costs less than the bytes it avoids. The existing exponent-packed
  kernel does not (+26-35% from memory on one thread). It decodes through a table and escapes; the 12-bit layout in ADR
  0068 is chosen so that decoding is a 16-entry byte shuffle (`vpshufb`, present on every AVX2 CPU) and a shift. That is
  a design to be tested, not a result. No estimate of tokens per second is made here.

## Limits

One node, one CPU family (Ice Lake Xeon with AVX-512 but not BF16/AMX, which ordinary business PCs may not have);
single-thread kernel and lossless figures, while the pilot runs two to four threads per peer; fixture weights for the
lossless timing (the census itself is on the real checkpoint); the thread count at which memory saturates was not
measured for the packed layout; the free-credit ceiling was checked before launch (USD132.32 remaining, gate USD109.26)
and the campaign ran 15.9 minutes from role creation to verified cleanup (compute upper bound about USD0.07 plus
storage); billing is not final and this is not an invoice. Cleanup verified: no instance, no volume, no stack, temporary
role deleted.
