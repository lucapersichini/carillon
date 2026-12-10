# ADR 0069: the resident form of low-escape BF16 matrices is the fixed 12-bit split layout

Date: 2026-10-31. Status: accepted and in force: the split layout is the default after the real four-peer pilot
confirmed it end to end ([PERF-103](../benchmarks/split12-pilot.md)). Builds on
[ADR 0068](0068-lossless-weight-representation-limits.md), whose gate it passes.

ADR 0068 closed the idea of storing values through identifiers and kept one lossless candidate: a fixed 12-bit layout
whose decode is a byte shuffle, to be adopted only if its kernel were bit-identical to BF16 inline and not slower from
memory with one, two and four threads. [PERF-102](../benchmarks/split12-layout.md) built the kernel and ran that gate on
the cloud CPU with real experts.

Findings that bind the decision.

- The layout cuts a row into tiles of 32 weights and keeps a 32-byte plane and a 16-byte nibble plane (12 bits per
  weight), plus a short per-row list of the weights whose indexed field is outside a 15-entry table. Of the two cuts
  built, the one that indexes the high byte of the word (sign and upper seven exponent bits) and keeps the low byte
  raw needs one table lookup and no merge; the one that indexes the exponent needs two lookups and merges and is slower
  in every regime measured.
- The kernel (AVX2/FMA, same accumulators, order and reduction as the production BF16 kernel) is bit-identical to it on
  every finite BF16 word, on authored fixtures with escape rates from 0 to 100% and on real experts.
- On real experts of two layers, from memory (201MB bank): 34.0-34.3% less time with one thread, 34.1-34.4% with two,
  30.5-31.1% with four; from the L3 cache 24-27%, 28-31% and 14-15% less; from the L2 cache about 10% less. The layout
  occupies 24.8% fewer bytes.
- On the real four-peer pilot (original BF16 OLMoE, 32 tokens per round, six rounds per setting) the layout gives
  bit-identical logits in every round, 19.4-19.9% less time per token (11.19 to 13.98 tokens/s with two CPUs per peer,
  12.26 to 15.21 with four), 22.5% less memory per owner (3,196 to 2,476MiB) and 20.6% less for the coordinator, and
  doubles the load-time derivation of a shard (5.0-5.4s to 10.2s), which a derivation on threads and vector
  instructions brought to 6.0s ([PERF-104](../benchmarks/split12-capacity.md)).
- Weights outside the table are rare in the experts (0.026% of the weights, 0.76-0.83% of the tiles), `o` and `v`
  (0.027-0.033%, 0.87-0.99%) and the head (0.037%, 1.2%). They are heavy in attention `q` and `k` (0.8-1.1% of weights,
  11-12% of the tiles) and the embedding (0.39%, 6%). A deliberately heavy tail (24% of the tiles escaped) makes the
  layout 4-7% slower than BF16 from memory on the cloud CPU, and 37-91% slower on the loaded Windows laptop.

Decision.

1. Matrices that are projected row by row (expert gate, up and down, attention `o` and `v`, the vocabulary head) keep
   in memory the high-byte 12-bit split layout instead of plain BF16 words, as default behavior and not a user
   option, since the real pilot confirmed the kernel result end to end. `set_resident_layout` selects the layout per
   process (default split12) and the pilot examples honor `MESH_LAB_RESIDENT_LAYOUT=plain` on an owned Linux node only,
   to attribute the gain. A matrix uses it when its columns are a multiple of 32, the CPU has AVX2 and FMA, the layout is at least 20%
   smaller than BF16 and at most 2% of its tiles hold an escape, all checked when the matrix is compiled; otherwise it
   stays plain BF16 with the unchanged kernel. Attention `q` and `k`, the embedding, the router and the norm vectors
   stay plain BF16 until a measurement shows a gain; the 2% limit is a placeholder between the 1.25% of tiles measured
   with a gain and the 24% measured with a loss (11% of `q` and `k` was never timed) and is revised with data.
2. The original BF16 tensors stay the format of record: the checkpoint, its SHA-256, the transfer to owners and the
   wire format do not change. The layout is derived at load, deterministically, and reconstructs every original word
   exactly (`decode_row`). Nothing in the product reads the plain words of a loaded tensor back (`bits()` is used by
   tests only).
3. Results are bit-identical to plain BF16 for any thread count, row range (`project_range`, row-sharded head), kernel
   and number of tokens, and the engine carries a test for each; the laboratory override restores plain BF16 for
   attribution, as the earlier speedups do.
4. Memory accounting. `Bf16Tensor::payload_bytes` stays the logical size (2 bytes per weight); `resident_bytes` reports
   the real size, and since [ADR 0070](0070-cache-accounts-resident-bytes.md) the cache and the shard admission account
   the real size (a reservation at the logical size before a load, the real size after it).
   The layout saves 24.8% of the bytes of the matrices it covers, 3.32GB of the 13.84GB of this model (96.5% of its
   weights are in the covered kinds); the pilot measures it as process memory.
5. Not decided here: a variable-length code of the exponent (33.5% instead of 25%, the decode not tested), an AVX-512
   or AMX kernel, a layout for `q`, `k` and the embedding, and CPUs without AVX2 (they keep plain BF16).

Consequences. The kernel is selected by runtime CPU detection and does not depend on the operating system; the cloud
measurements are on Linux nodes and the Windows ones (laptop, loaded) are indicative, so the escape limit is to be
checked on Windows PCs. The expert-side memory traffic of a token falls by about a quarter and the kernel by about a
third from memory; on the real pilot that is a fifth less time per token (a token also spends time in attention, the
router, the wire and the dense side) and a fifth less memory per peer. The cost is a load-time derivation of about 4ms
per expert (20ms before the derivation used threads and vector instructions), one more code path to keep bit-identical, and a dependence on the table of each matrix being representative: a checkpoint whose
experts have heavy exponent tails would fall back to plain BF16 matrix by matrix, which the escape threshold detects
at load and the census program can predict.
