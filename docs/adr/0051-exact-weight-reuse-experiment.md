# ADR0051: measure exact reuse and distributive sums separately from quantization

Status: experimental benchmark accepted; production integration deferred.

The real small-cache profile motivates weight reuse, while exact duplicated
weights might independently reduce resident storage and arithmetic. Approximate
quantization cannot answer whether lossless deduplication or distributive
regrouping is useful. Implement a separate authored-fixture full-SwiGLU/bank
benchmark with exact row interning, whole-expert interning and exact-value
distributive sums. Preserve nonlinear boundaries and input-scoped reuse; require
exact reconstruction and same-kernel bit equality where arithmetic is unchanged.
Use a fixed tolerance and explicit failing cancellation example for reassociation.

[Executed evidence](../benchmarks/exact-reuse.md) shows conditional row/expert
reuse benefits, no-duplicate overhead and distributive grouping regressions
against faer despite reduced multiplication count and encoded payload. Keep all
outcomes. No runtime kernel/default/cache/network/model format changes. No real
duplication-rate or token-throughput claim; audit pinned real weights in a future
authorized cloud experiment before choosing content/layout integration. Normal
integrity checks and resource budgets must remain if this reaches production.
