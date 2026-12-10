# Explicit cost refresh

`AdaptiveState::refresh` measures one caller-selected routed expert/lane without
modifying inference's placement history. It requires a verifier and limits
admitted attempts, including failures, to one per second per state. No hidden
probe is issued by inference. See [ADR0015](../adr/0015-explicit-cost-refresh.md).

Reproduce on Windows PowerShell from the repository root:

```powershell
$env:RUSTUP_TOOLCHAIN='stable'
$env:CARGO_INCREMENTAL='0'
./benchmarks/scheduler.ps1 -Refresh -Trials 3
./benchmarks/summarize-refresh.ps1
```

The harness builds release binaries, creates explicit mTLS credentials, and
runs three fresh independent requester/provider process pairs at each of
32/128, 256/1024 and 1024/4096 input/hidden sizes. Models have 16 synthetic f32
experts, top-k two, seed42, reference CPU backend, no quantization. Cache budgets
hold two decoded experts. Only local measurements seed the estimator: one
verified remote expert refresh introduces one previously missing alternative.
A complete subsequent adaptive output is checked against the reference.

The `bench-refresh ADDRESS` command uses the same TLS/cache/session flags as
`bench-adaptive`, but accepts no iterations or adaptive tuning options. Its
one-refresh operation is deliberately explicit. Preparation includes metadata,
local per-expert measurements, reference inference and state initialization.
Refresh wall time contains execution/RPC and caller verification. Inference
time contains its verifier. Command wall time contains those phases, while
process wall time additionally includes startup/CLI initialization and shutdown.
Do not sum these nested measurements.

This experiment has no matched no-refresh control and makes no speedup claim.
The remote cache can be application-cold; local weights are warmed during
preparation. OS pages, background load and thermal state are uncontrolled.
Fixed input, same host loopback, zero queue estimates: no physical LAN,
heterogeneous hardware, resource admission or automatic probing policy is tested.
Local seed measurements can contain first application-cache loads; the reference
then warms those weights before adaptive execution. One cold measurement is not
a steady-state cost estimate. Do not compare these placement choices to the
previous warm-calibration experiments as an improvement or regression.

## Executed result, 2026-10-23

Intel i7-1355U, RAM 34,029,125,632 bytes, Windows 10.0.26300,
Rust 1.98.1, Micron 2400A NVMe. Nine fresh process pairs passed: each checked
one remote expert and one full MoE output; maximum absolute error zero. Per-shape
medians over three trials, microseconds:

| Input/hidden | Whole refresh | Execution/RPC inside refresh | Subsequent full inference |
| --- | ---: | ---: | ---: |
| 32/128 | 4741.5 | 4732.8 | 39.4 |
| 256/1024 | 9588.8 | 9577.3 | 2424.0 |
| 1024/4096 | 95271.4 | 95239.8 | 24038.7 |

These refresh timings contain a first application-cache load of one remote
expert, not pure wire latency or measured physical SSD I/O. All providers had
one successful cache load, no eviction; hash checking/decoding is not separately
profiled. Subsequent inference selected zero remote experts for the small size,
one for medium/large in all three trials. This shows that the previously absent
alternative becomes usable, not that choosing it improves latency.

Raw attempts, including failures, are retained in
[bounded-refresh-results.json](bounded-refresh-results.json). Measurement
summaries and validation costs belong in the single
[performance index](performance-index.md).

Deterministic unit tests cover recovery from expired records, single-lane
updates, shared throttling after failed verification, preflight exclusion,
failed transport without retry, late verification without commit, and unchanged
assignment history. A real loopback socket test verifies the expert result;
the independent-process integration test uses mutual TLS and verifies both the
refreshed expert and complete inference. Logical expiry tests do not sleep to
simulate TTLs. One deadline test deliberately waits 110ms against a 100ms budget;
this is validation cost, not benchmark performance.
