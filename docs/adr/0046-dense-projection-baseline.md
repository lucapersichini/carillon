# ADR 0046: Explicit dense projection CPU policy, reference default

Date: 2026-10-28. Status: accepted for the synthetic R2 increment.

## Context

The previous matrixmultiply adapter covered gated experts only. Attention
Q/K/V/O and vocabulary output still used ordered reference dots, so that path
was not a complete optimized local baseline for distributed comparison.

## Decision

Reuse the existing MIT OR Apache-2.0 matrixmultiply0.3.10 dependency for dense
f32 projections. `ProjectionKernel` defaults to `Reference`; mutable setters on
`CausalAttention`, `DecoderStack` and `OutputHead` opt in independently. Expert
providers retain their separate `GatedKernel` selection. No new CLI/build flag
or automatic hardware-dependent default is introduced. Norm, router, RoPE and
attention scoring remain unchanged. Exclusive setters cannot mutate live
borrowed sessions. The existing tensor representation is retained; future
backends need not use this memory layout.

Use row-major input times transposed row-major weights through one batched
SGEMM with checked dimensions/pointer bounds and exclusive output storage.
Unsafe is limited to the documented synchronous mature-library call. Tensor
and caller payload admission remains active, but library packing/RSS is not
bounded by those budgets. No custom SIMD kernel, copied code or new license
obligation is introduced.

## Evidence and consequences

[PERF-072 report](../benchmarks/cpu-decoder-baseline.md) compares complete
resident synthetic decoding with identical weights, f32 and one thread,
rotated windows, full-logit tolerance and exact routes/greedy IDs. The extended
medium median regresses24.1%; small/large are close with wide overlapping
ranges and large reversed direction between runs. Retain reference defaults
and both reports. Neither global speedup nor the isolated benefit/cost of
dense SGEMM follows from this combined-mode experiment.

GEMV-specific mature kernels, larger batching, parallel CPU and checkpoint/SSD
conditions remain candidates for the fair real-model R2 baseline. They require
separate measurements before choosing a production CPU backend. This result
does not overturn historical per-expert mixed results or change cloud transport.
