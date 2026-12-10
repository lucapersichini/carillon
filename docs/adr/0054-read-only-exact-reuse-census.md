# ADR0054: inspect real-weight reuse before enabling execution

Status: accepted for diagnostic tooling, 2026-10-29.

Authored repeated-block benchmarks establish implementation mechanics but cannot
establish that pretrained experts contain useful repetition. Add a bounded
read-only library census and offline catalog example, with no downloads/inference
or adaptive-state mutation. Existing trusted bundle admission and f32/BF16 decode
remain the source of truth. Census memory is admitted before selected expert I/O.

Count full rows, fixed32-value blocks and per-row scalar groups exactly. Storage
equality ignores operation location; operation equality requires the same input
scope and block offset. Gate/up share input, down remains separate. Signed zero
and block length stay distinct. Full key equality resolves hash collisions.
No cross-expert operation reuse is inferred. A block/row census is not a proof
of useful distributive execution or an actual encoded compression ratio.

Stream one materialized expert at a time, bound both expert count and per-expert
work, expose declared/materialized/audited coverage, and fail rather than emit a
partial expert result. Do not run on workstation pretrained weights or start a
paid experiment merely to validate the tool. Authored positive, negative and BF16
controls, coverage and integrity tests precede a future authorized cloud audit.

See [PERF-078/report](../benchmarks/reuse-audit.md). Normal inference and the
PERF-077 optional selector remain unchanged. New census APIs are diagnostic;
production compression, accuracy and full-model gains remain unproven.
