# Resident synthetic decoder CPU comparison

Executed 2026-10-28, R2 first increment / PERF-072. This is a deterministic
synthetic Transformer/MoE, not pretrained inference. No model download, network,
VM or cloud resources were used. The previous [expert-only study](cpu-gated-kernels.md)
remains separate evidence. This comparison switches experts **and** dense
attention/vocabulary projections together; it does not isolate the effect of
adding dense projections alone.

## Workload and numerical gate

Each case has two layers, eight resident SwiGLU experts per layer, top-k two,
intermediate width twice hidden size, four query/KV heads, Q/K RMSNorm, RoPE,
residuals, embeddings, final normalization and a complete output head. Seed42,
prompt IDs [1,7,3,9], four greedy predictions, seven allocated KV positions.
Each request owns fresh session/KV state. Both modes use the same weights in
one process and the same conservative payload/workspace limits. Expert calls
are sequential on one native thread; matrixmultiply0.3.10 has no threading
feature. No affinity/core pinning or power/frequency control was enforced.

- Reference: ordered f32 dots for attention, head and expert projections.
- Matrix: mature runtime-dispatched matrixmultiply f32 SGEMM for Q/K/V/O,
  vocabulary head and gated experts. Norm, RoPE, router, attention scores and
  weighted aggregation keep their existing reference operations.

Before timing and after every round, compare all four vocabulary outputs with
absolute1e-5 + relative2e-4 tolerance and exact greedy IDs and selected expert
trace. Every timed request must retain the initial token and expert-ID trace;
a changed route aborts rather than benchmarking different selected work.
Both campaigns passed; first comparisons' maximum absolute errors are
6.56e-7 / 8.34e-7 / 1.31e-6 for small/medium/large. Repeated validation is on
the same three deterministic inputs; it is not a broad model accuracy study or
an independent PyTorch checkpoint oracle.

## Executed results

Windows x86-64, Intel Core i7-1355U, 34,029,125,632 bytes installed RAM,
Rust1.98.1, Cargo release profile, f32. RAM-resident weights, no quantization,
SSD reads, serialization or network in request timing. Storage/network hardware
is therefore outside this experiment. Native model construction is separately
timed; request clocks include KV/scratch allocations, attention, routing,
expert computation, final head, greedy selection and tiny observer/route checks.
They exclude weight initialization, kernel selection and model-view creation.

The extended campaign has twelve rounds, each with ABBA then BAAB alternation
by round and five requests per window: 24 windows / 120 requests per backend
per case. Values below are **median (min–max) window means**, in milliseconds
for an entire four-prediction request, not per-token averages or p95s.

| Case | Hidden / vocabulary | Weight payload bytes | Reference ms | Matrix ms |
| --- | --- | --- | --- | --- |
| small | 128 / 512 | 7,352,832 | 1.675 (1.372–2.246) | 1.741 (1.429–2.278) |
| medium | 256 / 2048 | 31,482,880 | 7.120 (6.725–8.577) | 8.836 (8.218–10.327) |
| large | 512 / 8192 | 142,657,536 | 48.794 (34.349–66.078) | 48.076 (38.095–78.710) |

The medium median is24.1% higher with matrix. Small differs by3.9%, large
by1.5% in the opposite direction, with overlapping ranges; these data do not
establish a reliable winner there. The initial shorter six-round/two-request
campaign had medians reference/matrix1.735/1.762,7.747/10.118 and57.829/72.659ms.
Its large-case reversal and wide ranges motivated the extended measurement;
retain both rather than selecting only a favorable run. No compilation/test
process ran concurrently with the measured child. Background OS activity,
frequency, thermals, hybrid-core placement and cache state remain uncontrolled.
Case order is fixed small→medium→large; weights are shared, OS/hardware caches
are not reset. First calls always reference then matrix, so those raw fields
are **not** a fair cold-cache comparison.

Extended construction clocks small/medium/large3.584/14.273/66.158ms are
synthetic weight generation plus object construction, not checkpoint load
latency. Whole runner clocks initial5.449s / extended16.240s include setup,
validation, measurement, sampling and export: do not add them to nested
inference timings. Windows child process sampled OS lifetime-peak working set
was150,589,440bytes and sampled private commit147,136,512bytes in the extended
run, sampled every100ms. These process-wide measurements include weights and
both modes and may miss final peaks; they are not per-backend allocation
comparisons or a hard RSS ceiling. Matrix internal packing, allocator overhead
and observer captures are outside tensor payload budgets.

## Reproduce without model access

Build before timing, then run only this synthetic example:

```powershell
cargo build -p mesh-model --example cpu-decoder-bench --release --locked
python benchmarks/cpu_decoder_baseline.py --binary target/release/examples/cpu-decoder-bench.exe --metadata metadata.json --output NEW_RESULTS_DIRECTORY --rounds 12 --iterations 5
```

`metadata.json` must contain only `cpu_model` (string), `ram_bytes` (positive
integer), `rust_version` (string, from rustc --version). Supply actual generic
hardware values, without host/account/endpoint data. Linux uses the executable
without `.exe`; numerical correctness is tested in CI on Windows/Linux, but
only Windows is measured here. Runner memory sampling is Windows-only; other
platforms export null. Python is an optional stdlib developer harness, not a
production runtime dependency. Direct native execution `cpu-decoder-bench 12 5`
exports JSONL without Python or memory metadata. Both arguments are bounded1..20;
runner has an owned-child300s deadline and requires a fresh output directory.
Invalid repetitions/debug builds, missing/duplicate/reordered windows and
nonfinite costs are rejected. Failed output is retained.

[Initial raw JSONL](cpu-decoder-results/initial-raw.jsonl),
[initial summary](cpu-decoder-results/initial-summary.json),
[extended raw JSONL](cpu-decoder-results/extended-raw.jsonl) and
[extended summary](cpu-decoder-results/extended-summary.json) retain every window.
Summaries record executable SHA256 and LF-normalized source fingerprint;
After measurement, Clippy required collapsing a nested route-guard `if` into
a let-chain; no arithmetic, allocations, timing boundary or predicate changed.
The source fingerprint describes the measured nested-if form, not that later
syntactic lint fix. The measurement used the working feature branch based on123b128, hence the honest
`source_dirty_at_run=true`. The runtime source fingerprint covers engine/model
Rust sources and this example, not the dependency/compiler binaries; Cargo.lock
and pinned toolchain complement it. Offline tests validate window admission and
the complete tiny decoder; CI does not execute performance timing or real weights.

## Decision and remaining R2 gate

[ADR0046](../adr/0046-dense-projection-baseline.md): keep reference defaults,
expose matrix as an explicit library/benchmark experiment. No CLI or cloud-model
selector is added here. The combined adapter shows no consistent whole-workload
benefit on these small shapes; packing/reduction overhead is a hypothesis,
not a measured decomposition. Preserve the fallback and unsuccessful results.

R2 remains incomplete: compare mature GEMV/batched execution and matched
thread/core allowance on a real checkpoint, same prompt/context/output, memory
budgets and cache residency; separate SSD loading, initialization, prefill and
decode; then measure the matched distributed counterpart. Real weights remain
cloud-only under the user's current constraint, with no paid campaign launched
or authorized by this synthetic benchmark. No conclusion about optimized
four-core inference, twenty peers, beyond-one-node capacity, Qwen support or
business usefulness follows from these measurements.
