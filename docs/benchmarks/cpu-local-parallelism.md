# Bounded local expert parallelism

2026-10-28, R2 second synthetic increment, indexed under PERF-072. Compare the
same local decoder/reference arithmetic with direct serial expert calls and
private reusable Rayon pools of1/2/4workers. This is neither a network test nor
a comparison of different models or arithmetic libraries. No real checkpoint,
VM, cloud resource or download is used.

## Implemented API

`parallel-cpu` is off by default in mesh-engine/mesh-model. It enables
`LocalExpertPool::new(1..=4)` and synchronous `execute(experts,input,budget,kernel)`.
The private fixed pool uses Rayon1.12.0, already in Cargo.lock through optional
tokenizer dependencies; no global Rayon pool is modified. Stack request2MiB per
worker lies outside payload budgets. Mutable ownership admits one call per pool,
groups are1..32, all dimensions/input/budget checks precede execution, indexed
collection preserves requested result/error order. All selected jobs join before
return, including arithmetic failures; no detached work or automatic retry.
The budget is a conservative sum of ALL selected expert scratch plus retained
outputs, independent of actual concurrency. Shared input/weights, reference-list
and allocator metadata/thread stacks/library packing remain excluded.

The pool performs expert-level parallelism only. It does not split a single
matrix across threads or parallelize attention/head/router. Running kernels
cannot be preempted or cancelled by this API. Fixed workers are not CPU usage,
process-wide thread or RSS limits; callers can create multiple pools. This is
not the multi-session fairness/cancellation work planned in R4. No service,
network protocol, ordinary CLI or cloud-model behavior changes.

## Matched synthetic workload

Same seeded fixture as [the previous CPU comparison](cpu-decoder-baseline.md),
extracted into `examples/support/cpu_decoder.rs` without changing its arithmetic.
Two layers, eight experts/layer, f32 reference Q/K/V/O/head and expert dots,
four query/KV heads, Q/K RMSNorm/RoPE/residuals, four prompt IDs and four greedy
predictions. Hidden/intermediate/vocabulary:128/256/512,256/512/2048,
512/1024/8192. Each shape has a separate top2 and top4 case; do not compare these
as equal work. Weight payload7,352,832 /31,482,880 /142,657,536bytes is identical
across top-k and modes; fresh KV/session per request. All modes share one resident
weight bank per case. No affinity/power/thermal control, cache flush or artificial
network delay. Case order small→medium→large, top2 then top4. Build/tests do not
run concurrently with timing.

Eight rounds rotate a Latin-square order across direct/1/2/4 then reverse the
next four rounds. Each mode occupies each timing slot twice per case. Three
requests/window:8windows and24timed requests per mode/case,192windows total.
Reference logits, greedy IDs and routed experts are checked before timing and
for all four modes after each round, with zero absolute difference required;
every timed request must preserve initial routes and token IDs. These are
repeated deterministic synthetic inputs, not independent real-model accuracy.
All checks pass;3new pool tests cover ordering/both kernels, budgets/input
admission and arithmetic failure followed by successful reuse. A complete tiny
decoder test verifies bitwise identical output across all worker/top-k modes.

## Measured Windows result

Windows x86-64, Intel Core i7-1355U,34,029,125,632bytes installed RAM,
Rust1.98.1 release, Rayon1.12.0. **Median window mean milliseconds for an entire
four-prediction request**, not per-token rate or p95:

| Shape | Top-k | Direct serial | Pool1 | Pool2 | Pool4 |
| --- | --- | --- | --- | --- | --- |
| small | 2 | 2.074 | 2.140 | 2.954 | 2.983 |
| small | 4 | 3.384 | 4.046 | 3.725 | 3.410 |
| medium | 2 | 7.860 | 9.760 | 9.927 | 8.443 |
| medium | 4 | 12.779 | 12.880 | 10.037 | 9.914 |
| large | 2 | 50.820 | 48.141 | 44.490 | 48.480 |
| large | 4 | 91.138 | 101.532 | 68.710 | 60.205 |

Top4 medium/large pool4 medians are22.4%/33.9% lower than direct serial in this
run (1.29x/1.51x ratios). Top2 small pool2 is42.4% slower, medium pool2 is26.3%
slower; top4 small remains near direct. More workers are not uniformly better.
Top2 has at most two useful concurrent expert jobs regardless of a four-worker
pool; sequential dense/attention work remains on the critical path. Large top4
ranges direct68.035..127.414ms, pool2 64.666..84.753ms and pool4 53.894..65.230ms.
Large top2 ranges overlap broadly: direct40.292..67.566ms, pool2 31.147..52.444ms,
pool4 35.807..68.122ms. Background scheduling, frequency, cache and hybrid core
placement are uncontrolled, so these are provisional workload-specific
measurements, not a general four-core speedup or an optimum worker count.

Timing includes all per-request KV/workspace work, routing, serial dense
compute, reference-list allocation, pool submission/scheduling/join, expert
computation, head, argmax and small route/observer checks. Resident weight and
pool creation are outside timing. Pool1 helps expose submission/thread-placement
effects, but subtracting its clock does not independently measure pure queue
cost. Model setup7.358/3.739/13.252/14.823/85.203/108.720ms and pool builder
returns0.036..0.142ms are separately recorded; pool build is not a measured
all-worker readiness barrier. Untimed warm checks precede timed rounds.

Three pools coexist per case:seven worker threads in total plus the caller,
although only one pool is used per invocation. Idle pools may affect the process;
this is not a process capped at four threads. Caller performs dense work then
waits for a group; no nested parallel numerical library is active. Whole runner
21.533s includes setup/checks/timing/export; do not add it to nested inference
clocks. Sampled Windows child lifetime peak working set149,577,728bytes and
private commit146,321,408bytes at100ms are process-wide, not per-mode peaks or
hard bounds. Thread stack reservations need not be physically resident.

## Reproduce and limitations

```powershell
cargo build -p mesh-model --example cpu-parallel-bench --release --features parallel-cpu --locked
python benchmarks/cpu_parallel_baseline.py --binary target/release/examples/cpu-parallel-bench.exe --metadata metadata.json --output NEW_RESULTS_DIRECTORY --rounds 8 --iterations 3
```

Metadata is the same strict generic cpu_model/ram_bytes/rust_version JSON as
[the earlier runner](cpu-decoder-baseline.md). Native direct command
`cpu-parallel-bench 8 3` exports JSONL without Python; Linux omits `.exe`.
Arguments1..20, fresh output required, runner owns a300s child deadline. Python
is stdlib developer tooling; default Rust builds remain unaffected. Runner
rejects debug/incomplete/nonfinite/reordered or unequal-arithmetic reports.
Other OSes export null memory fields; Windows-only performance evidence here.

[Every timing window](cpu-parallel-results/raw.jsonl) and
[summary with source/executable hashes](cpu-parallel-results/summary.json)
retain minima/maxima, model/pool setup and process memory. Measured working
branch based on1a585ad is honestly marked dirty; LF-normalized fingerprint covers
engine/model Rust sources, shared fixture and parallel example, complemented by
Cargo.lock and pinned toolchain. Offline Python tests recompute saved evidence.

Decision [ADR0047](../adr/0047-bounded-local-expert-pool.md): retain serial/default
build behavior, expose this bounded library experiment. Useful parallel work can
outweigh local dispatch on larger top4 fixtures; small groups can lose. This
neither establishes that network distribution wins nor that this is a complete
optimized CPU baseline. R2 still needs mature GEMV/batched kernels, parallel dense
execution and a matched real-checkpoint/thread/cache/SSD comparison. Real models
remain cloud-only; no paid experiment is launched by this change.
