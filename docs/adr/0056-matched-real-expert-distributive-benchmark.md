# ADR0056: compare exact distributive grouping against faer on resident experts

Status: accepted experimental method, 2026-10-29; cloud outcome separate.

PERF-078 found a43.9982%theoretical reduction in scalar multiplies in16OLMoE
experts, but no within-expert row/32-block reuse. Count reduction cannot establish
speed or compression. Compare the existing exact group kernel with sequential
faer under identical f32 weights, vector inputs and complete SwiGLU semantics.

Use fixed input/tolerance/work bounds, native scalar-reference and pairwise
correctness checks, alternating paired windows, separate load/copy/build costs,
logical representation sizes and Linux benchmark-process peak RSS. Preserve
accuracy failures and regressions, including the prior authored scalar slowdown.
No runtime automatic selection, model outputs, precision or defaults change.

Pretrained execution stays in the dedicated cloud lab. The explicit one-node
`expert-benchmark` plan is distinct from read-only `reuse-audit`; both retain
source-integrity/private-network/TTL/budget guards. Any cloud result must state
fixed/nonrandom coverage and avoid whole-model, distributed or token-rate claims.

See [PERF-079 method](../benchmarks/distributive-catalog.md).
