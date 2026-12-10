# Exact reuse: literature assessment and bounded next experiments

Reviewed 2026-10-29 against source revision
6a3443c2317be30ed63f23426f75a85ec044db21. External research input: version 2,
SHA256 `1474a5eaa6da49f4797e88f98499efc9b2a3543fb3551b6325260af10e3102e3`.
This assessment adds no runtime feature, benchmark result or cloud campaign.
No upstream implementation is copied or dependency introduced.

## Decision

Keep ADR0057: reject promotion of the **current** row-wise scalar-group kernel.
Do not generalize its regression to every lossless representation or arithmetic
reuse algorithm. Investigate byte reduction and operation reuse as separate
objectives, measuring their combination only after each is understood.

The external review supplies relevant precedents, but its universal negative
claims and several numerical/format assumptions need qualification. Its proposed
thresholds are hypotheses, not measured admission rules for Mesh-MoE.

## What the existing experiment establishes

[PERF-079](../benchmarks/distributive-catalog.md) compares the same resident
decoded f32 weights, precision, dimensions and inputs. It is a valid comparison
of the two implementations actually executed. Faer takes 0.896–0.958 ms versus
24.541–24.682 ms for grouping; all 16 experts lose. This does not measure a future
BF16 streaming kernel, cross-row product table, DAG optimizer or full-model
token throughput.

The current `Groups::project` in
`crates/mesh-model/examples/stack_support/exact_reuse.rs` traverses row-local
groups and input-column indices using scalar Rust loops. Gate and up are
processed separately. It has no explicit SIMD implementation or cross-row
product memoization; generated instruction paths have not been profiled.
Logical payload is `8*groups + 2*coefficients + row-offset overhead`, about
1.62 times dense f32. This includes unique weight values, not just metadata.
It is not a process-RAM ratio or a measurement of DRAM traffic.

The census totals imply an average 1536 coefficients and 860.187 groups per row,
with 1.78566 coefficients per group. Gate/up rows have 2048 coefficients, down rows
1024. The review's approximately 1147 groups applies a global fraction to a
2048-wide row; the aggregate census does not establish that per-projection
statistic. Neither distinct counts per row nor their average establishes
column cardinality, collision entropy, pair frequency or cross-expert reuse.

Payload divided by elapsed time is an **effective payload rate**, not measured
DRAM bandwidth. Cache residence, actual vector instructions, branch misses and
frequency remain unmeasured. A plausible branch/indirection explanation for
26 times slowdown is not an independently established cause.

## Primary-source findings and limits

| Source inspected | Relevant finding | Limit on transfer to this project |
|---|---|---|
| [SumMerge, ICS2021](https://cwfletcher.github.io/content/research/2021.ics.summerge.paper.pdf), sections4 and5.1 | Offline shared-sum graphs, CPU implementation; its tested implementation loses overall speedup at four or more distinct weights | Quantized convolution experiments; fully connected layers are explicitly run dense. SIMD exploits spatial positions. This is neither an OLMoE FC result nor a universal alphabet threshold |
| [CREW, arXiv2107.09408v2](https://arxiv.org/abs/2107.09408v2) | Products of distinct weights and the same input are reused through an indexed buffer | A specialized hardware accelerator. Its gains are not CPU measurements or guaranteed for BF16 |
| [Mailman, author-hosted paper](https://www.cs.yale.edu/homes/el327/papers/matrixVectorApp.pdf) | Finite-alphabet preprocessing can reduce matrix-vector arithmetic | The small-alphabet complexity bound does not prove that all other algorithms fail on a particular BF16 matrix |
| [Grammar-compressed matrices, PVLDB2022](https://www.vldb.org/pvldb/vol15/p2175-tosoni.pdf) | Dictionary/grammar structure supports operations without complete decompression | Dataset-dependent compression and performance. A difficult database matrix does not establish OLMoE's unmeasured pair structure |
| [AWARE, SIGMOD2023](https://mboehm7.github.io/resources/sigmod2023a.pdf) | Choose representation and execution plan for workload time, rather than compression ratio alone | Applicable design lesson; reported dataset speedups are not Mesh-MoE results |
| [DFloat11, arXiv2504.11651v3](https://arxiv.org/abs/2504.11651v3) | Lossless BF16 entropy coding with online GPU decompression | Supports investigating exact compression; neither its GPU kernel speed nor reported savings has been replicated on our CPU/model |
| [ZipNN, arXiv2411.05239v2](https://arxiv.org/abs/2411.05239v2) | Lossless compression reduces model storage and transfer | Compression is not proof of faster CPU expert execution |
| [ZipLLM, arXiv2505.06252v3](https://arxiv.org/abs/2505.06252v3) | Tensor deduplication and XOR deltas exploit related model families | Storage across model variants, not elimination of expert arithmetic inside one checkpoint |

The external review's pinned llama.cpp BF16 dispatch claim could not be
independently retrieved in this assessment. Do not treat it as verified here or
extend it to every backend/path. Other references explicitly marked as cited
from memory remain unverified. Licenses of any newly integrated implementation
must be checked at its exact revision before code reuse.

## Corrections that affect experiment design

1. **An ordinary f32 baseline is valid.** BF16 coefficients widened exactly to
   f32 preserve their values. A BF16-storage/f32-activation/f32-accumulation
   implementation is an additional useful capacity/bandwidth baseline, not a
   demonstrated faster replacement. Count conversions, scratch, checks and
   initialization. Do not round activations to BF16 to make the comparison
   faster while calling its precision identical.
2. **Fewer multiplications need not mean less execution time.** FMA can combine
   multiplication and accumulation; indexing, gathers and extra additions can
   erase reuse benefits. Conversely, neither an FMA nor a lookup has a universal
   cost independent of SIMD, cache, layout and workload. This is a cost-model
   warning, not a proof that product reuse can never win.
3. **Equal coefficients do not imply equal operations.** Reuse a product only
   for identical coefficient bits and identical input bits/index. Gate/up share
   the same input; down consumes a different intermediate. Experts on different
   peers may have equal products yet require extra communication to share them.
4. **Product caching also has an FMA rounding issue.** Even preserving addition
   order, rounding a product before adding can differ from fused accumulation.
   With BF16-representable `w=1+2^-7`, f32 `x=1-2^-23`, and
   `a=-(1+2^-7-2^-23)`, separate f32 multiply/add yields 0 while one fused rounding
   yields `-2^-30`. Thus bit-exact weights, bit-exact cached scalar products and
   bit-exact final output are separate contracts. Reassociation needs existing
   fixed tolerances and cancellation tests, not a relaxed threshold.
5. **A heuristic DAG is not an optimality certificate.** A valid found DAG
   supplies achievable arithmetic savings. Failure to find enough sharing does
   not upper-bound all possible CSE savings. It can justify a bounded engineering
   stop for that search method, but not mathematical impossibility.
6. **Matching an i.i.d. null model is not enough to reject reuse.** Independent
   draws from a tiny alphabet can still yield exploitable repeated products and
   patterns. The control distinguishes excess correlation; measure actual
   repeats, encoded bytes and execution cost as well. Do not derive collision
   entropy from the existing aggregate group count.
7. **The candidate encodings need complete specifications.** A 4-bit code has
   16 states: reserving one for escape leaves 15 direct dictionary entries, not 16.
   Specify exception positions, alignment, dictionaries and offsets and count
   all bytes. A 10-bit index is smaller than a 16-bit weight; whether dictionary,
   product scratch and indices together save memory must be computed. A dense
   residual path still reads its zeros unless an explicit sparse kernel skips
   them. With metadata excluded, 12 rather than 16 bits saves 25% of weight bytes; this
   is not measured RAM or time savings. Exception frequencies and decode speed
   on this model remain unknown.
8. **Memoization keys need identity and collision handling.** Include model
   revision, expert, input shape/bits and numerical implementation. A fast hash
   alone does not establish input equality. Account for bounded entries,
   verification, misses and invalidation before attributing savings.

## Next experiments, in order

These are proposed work, not implemented capabilities or scheduled paid runs.

1. **Local authored controls and cost accounting.** Sweep alphabet size, skew,
   same-column repetition, shared gate/up patterns and exponent escape rates.
   Include unique and cancellation controls. Reproduce the FMA rounding case.
   Compute exact payload including offsets/dictionaries and bounded scratch.
   Use ordinary desktop ISA detection and fallbacks; AVX-512 is not required.
2. **Separate byte traffic from arithmetic reuse.** Compare faer f32 with a
   bounded BF16-storage/f32-compute prototype; then test lossless exponent
   coding separately. Independently prototype a bounded cross-row product or
   shared-sum plan on favorable authored controls. Time plan construction and
   per-input table construction separately. Treat exponent coding as storage
   compression, not evidence of eliminated arithmetic. Do not require one
   candidate to succeed before testing the other.
3. **Matched resident and streaming measurements.** Rotate enough authored
   experts to exceed cache as well as repeating one expert; report actual
   platform/cache limits and measured counters when available. Compare complete
   SwiGLU with identical inputs, thread budget, numerical thresholds and timing
   boundaries. Batch 1 and multiple independent inputs are different workloads;
   batch throughput must not be presented as single-request decoding speed.
4. **Only after a local case is credible:** request a separately budgeted real
   checkpoint audit of per-matrix/column entropy, top-value coverage, product
   table occupancy, shared-sum structure and exponent escapes. Start from a
   bounded sample and expand if evidence justifies it; neither all 1024 experts
   nor a bare-metal machine is necessary for the initial screen. Keep real
   weights off the workstation. Cross-expert opportunity requires actual
   co-activation and placement data, not only concatenated matrices.

Promote only a measured useful representation/kernel under an explicit
numerical contract and resource bounds. Retain faer fallback and preserve
negative results. Capacity savings can justify a storage option even if it
does not reduce hot compute latency; record those outcomes separately in the
single [performance index](../benchmarks/performance-index.md).

Subsequent implementation: [PERF-080 screening](../benchmarks/lossless-reuse.md)
executes authored storage/product/pair controls, then a guarded SIMD refinement.
It retains numerical failures, identifies a promising BF16 storage path and
keeps arithmetic reuse results distinct from that gain. The real-weight audit
and general shared-DAG kernel remain proposals.
