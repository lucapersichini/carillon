# ADR 0068: what a lossless representation of the BF16 weights can and cannot give

Date: 2026-10-31. Status: accepted as a limit and a gate; no representation is adopted. Builds on
[ADR 0058](0058-experimental-bf16-owned-cpu-adapter.md) and [ADR 0055](0055-real-weight-reuse-census-decision.md).

The owner asked whether the model could be stored, read and written in a more compact form by giving every distinct
value an identifier and not reading what is equal. The multiplication side was rejected earlier (fewer multiplications
but 26 times slower and 62% more bytes). What was missing was the data itself and the cloud CPU, which
[PERF-101](../benchmarks/weight-census.md) measured on the real original-BF16 checkpoint (6.92 billion weights).

Findings that bind the decision.

- The 16-bit values carry 10.52 bits each (pooled), 2.60 of them in the exponent. Sign and mantissa carry 7.92 of
  their 8 bits. The exponent given the previous weight or the column is not materially cheaper (2.59 and 2.56 bits against 2.60). The
  lossless ceiling is therefore 34% of the bytes (Huffman exponent plus 8 raw bits: 33.5%; a fixed 12-bit layout: 25%).
- Equal values exist (half of a 2048-wide row is distinct) but are coincidences of draws from about ten thousand codes per kind: no zeros,
  0.1% equal to the previous weight, the most frequent value 0.18%. A per-row dictionary with indices costs 19.3 bits
  per weight against 16.
- On the cloud CPU the single-thread kernel gives 25.7GB/s from L2 and 11.9-12.9GB/s from memory; the exponent-packed
  lossless layout (-24.1% bytes) is 26-35% slower than BF16 inline when the weights come from memory and 68% slower
  from cache, so decoding, not memory, limits it. The CPU has AVX-512 (no BF16 extension, no AMX).

Decision.

1. Weights are not stored, read or written through value identifiers, per-row dictionaries or any scheme that records
   which positions are equal. It costs more than the 16 bits it replaces.
2. The original BF16 tensors stay the format of record: verified by SHA-256, read from the checkpoint, sent to owners.
   Any smaller form is derived from them at load, deterministically, and reconstructs every BF16 word exactly.
3. The only compact form worth testing is a fixed 12-bit split layout: one byte plane with sign and mantissa, one
   nibble plane with the index of the 15 most frequent exponents (99.95% of the weights; the rest through a short
   escape list), decoded by a 16-entry byte shuffle. It saves 25% of the memory of every peer (3.46GB of 13.84GB here)
   and, where memory bandwidth is the limit, up to the same share of the bytes read. Huffman-coded exponents (33.5%)
   are not pursued: variable-length decoding is slower than the table lookups that already failed to pay.
4. Gate before any integration. A kernel of the 12-bit layout must (a) return bits identical to BF16 inline, (b) not be
   slower than BF16 inline when the weights come from memory with one, two and four threads on the cloud nodes, and
   (c) keep its escape handling off the hot path. If (b) fails, the layout is not a default; whether a 25% smaller
   footprint justifies a slower kernel for a peer whose RAM is the limit is then a separate decision, because speedups
   here are default behavior and not a user choice.
5. No AVX-512 kernel now. The measured gap between cache and memory rates shows memory, not the vector width, limits
   a single token. This changes when several sessions are batched so that one read of the weights serves many tokens;
   then the cache-resident rate becomes the ceiling and a wider unit is worth measuring.

Consequences. The idea of working on identifiers instead of values is closed for these weights by measurement, with the
reason recorded. The remaining lever from the data is a quarter of the bytes, and it is conditional on a decode that is
not yet written. The census program `weight-census` and the `--dram` mode of `lossless-reuse-bench` stay in the
repository so the same numbers can be reproduced for a larger licensed MoE before any decision is repeated for it.
