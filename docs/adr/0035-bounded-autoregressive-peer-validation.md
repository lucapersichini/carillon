# ADR0035: bounded greedy feedback before distributed scaling

Status: accepted for development validation; no production model loader/default.

The position-zero full model trial does not validate context reuse or native
feedback. Extend the selected-weight fixture to two actual greedy predictions,
using a complete-prefix PyTorch oracle against Rust's incremental K/V path.
Retain the prior component/full-depth numerical criteria and transactional
head-error retry at a nonzero cache position. Do not infer quality or long-context
correctness from this narrow trace.

Bridge layer-qualified expert callbacks to the existing authenticated protocol
with a deterministic flattened ID and a verified local catalog. Keep original
per-layer routing in the coordinator. Start with even/odd placement across two
Windows processes; do not redesign discovery or promise parallelism before
complete graph composition is verified. Existing transport limits apply.

Observe two concurrent sessions only with per-request TLS and bounded process
count. The current persistent/QUIC development servers serialize connections;
they cannot establish fair service between users. Queue admission, per-request
scheduling, shared dense-weight sessions, parallel expert groups and physical
LAN resource enforcement remain follow-up work. No cloud/VM/driver changes.

All adapters are opt-in, use bounded verified local source weights, preserve
failed runs, and export sanitized evidence under PERF-048. See the detailed
[experiment guide](../benchmarks/autoregressive-model.md) for activation, resource
boundaries, privacy, timeout and concurrency limitations.
