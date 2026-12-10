# Online estimates and placement stability

## Scope

The opt-in `bench-adaptive` command compares local, static remote, frozen-cost
and online two-lane inference. It seeds both schedulers from the same calibration.
Only the online strategy's selected jobs update its observations, after a local
reference verifier accepts the full output. Baseline executions are not imported
as free exploration. The default node/DHT placement policy is unchanged.

[ADR0014](../adr/0014-online-cost-observations.md),
[estimator](../../crates/mesh-scheduler/src/online.rs),
[runtime](../../apps/mesh-peer/src/adaptive.rs),
[raw release attempts](scheduler-online-results.json),
[summary script](../../benchmarks/summarize-online.ps1).

## Observation semantics

Records are process-local and bounded at 128. The profile includes model content,
layout/backend, exact remote TLS leaf, endpoint and transport/session domain; each key also identifies the
expert and local/remote lane. Mean and absolute deviation update with weight 1/4,
using integer nanoseconds and upward rounding. Estimated job cost is mean plus
deviation. This is a variability heuristic, not a statistical confidence bound.

TTL defaults to ten seconds and can be configured up to 300 seconds. Expiry is
exact at the boundary. Calibration retains the completion time of the actual
median observation. Runtime completion time and feedback ingestion time remain
separate; waiting for another lane does not refresh old work. Future, expired,
duplicate/out-of-order and >60-second samples are rejected. Expired records are
filtered on reads and pruned on accepted insertion; retained count can include
expired entries until that pruning happens. Deterministic oldest-first eviction
keeps memory bounded.

The previous assignment is repriced using current costs, rather than retaining
its old predicted finish time. A new assignment must improve predicted critical
path by more than max(50 us, 5% of the repriced old path). Eligibility loss forces
a valid alternative regardless of margin. Changed model/target/endpoint or route
order does not reuse inappropriate assignment history. Runtime rechecks the
explicit assignment against current metadata, routes and eligible costs before
dispatch. Execution or verifier failure commits neither partial observations nor
the tentative assignment. Already committed remote work is not rolled back or
replayed; workers are joined as in ADR0013.

An unchosen lane receives no new data. When it expires, it becomes ineligible;
the system does not invent a cost or automatically execute exploratory work.
New/unprofiled routed experts and all-expired alternatives require explicit
recalibration or the separately implemented
[explicit refresh API](bounded-refresh.md). An unused peer becoming faster cannot
be discovered from these observations alone. The historical four-strategy
experiment below does not use refresh. Availability integration, queue
telemetry and real resource admission remain follow-up work. This does not add
verified contribution, a hard RSS limit or several remote lanes.

## Executed release experiment

2026-10-23, Intel Core i7-1355U, RAM 34,029,125,632 bytes, Windows 10.0.26300,
Rust 1.98.1, Micron 2400A NVMe SSD. Reference Rust f32, no quantization,
16 experts/top-k two/seed42, two same-host processes using persistent mutual TLS.
Three fresh process pairs per shape, twenty iterations per pair. Four strategies
rotate order, so each occupies every position five times per process.

Three attempts are retained: the first collected online observations and timings;
the second added matching frozen-execution/forecast instrumentation; the third
verified the final transport/session domain binding. Each attempt
checked **720 complete MoE outputs** against the reference. Latest maximum absolute
error is zero. Initial cache calibration is the same for frozen/online; queues
are assumed zero. Each executing cache holds two expert payloads (1/5/65 MiB),
loaded exactly two experts and had no evictions. Payload is not process RSS.
OS pages, power/thermal state and background load are uncontrolled.

Latest pooled means, milliseconds, sixty correlated samples per strategy/shape:

| Input / hidden | Local | Static remote | Frozen | Online |
| --- | ---: | ---: | ---: | ---: |
| 32 / 128 | 0.01733 | 1.01014 | 0.02631 | 0.03088 |
| 256 / 1024 | 0.53866 | 1.27709 | 0.62107 | 0.57296 |
| 1024 / 4096 | 9.63686 | 10.28156 | 5.54253 | 5.57810 |

The latest large frozen/online p50 values are **5.4426 / 5.4479 ms**, p95
**6.8589 / 6.5279 ms**. Online and frozen placement are similar here; no stable
online latency advantage is established. In the second retained attempt, the
frozen sample at input1024/trial0/iteration5 was **294.8843 ms** (execution
294.8661 ms), with one persistent connection and zero recorded session failures.
Its cause was not profiled and it remains in that attempt's summaries. That attempt's large p50 was
**5.8820 ms frozen / 5.9397 ms online**; p95 is **8.0741 / 8.0871 ms**. Those
central/tail values are close, unlike the means. No sample was trimmed and no
network/OS/antivirus/scheduling cause is asserted.

Small and medium online plans stay local in all sixty latest samples. Large
plans use one local and one remote expert throughout. Latest decisions are
three initial and 57 unchanged per shape; the second attempt additionally
recorded four `Switched` and seven `HeldByMargin` decisions on large jobs,
alongside three initial and 46 unchanged decisions. Those changes moved which
expert was remote, preserving a one-remote count. Each sample's
expert/lane observations expose the assignment. There were 120 accepted job
observations per shape and zero rejected ones. Each process starts with four
seed records; aggregate sample count after iteration i is exactly 4+2*(i+1),
which the harness asserts. This confirms that baseline jobs did not feed online
learning. The live experiment does not force expiry; exact expiry is tested
with logical time separately.

Mean absolute forecast error (us), frozen / online, using matching execution
phase timers that exclude selection/planning:

| Input / hidden | Frozen | Online |
| --- | ---: | ---: |
| 32 / 128 | 5.91 | 6.47 |
| 256 / 1024 | 171.39 | 210.95 |
| 1024 / 4096 | 1898.87 | 908.33 |

Small/medium mean error becomes worse. Latest large median absolute error is
**1627.10 us frozen / 667.21 us online**, improving in this repeat. In the second
attempt large mean error was outlier-dominated and median error was
**627.80 / 754.77 us**, worse online. Feedback is functioning, but improved
forecast accuracy at all sizes/host states is not established.
Add load/hardware changes and more trials before choosing another update rule or
margin. These are observations on one host, not physical LAN measurements.

## Timing boundaries and costs

The four per-strategy total timers include output verification in this command.
`adaptive_us` also includes observation lookup, selection, verification and
feedback commit. `selection_us` is nested; `adaptive_execution_us` and
`frozen_execution_us` cover dispatch/join/aggregation after planning. Predictions
cover the modeled lane critical path; worker setup, aggregation and runtime
overhead can still cause forecast error. Do not add nested timers or assume
measured full RPC time is isolated network latency. Calibration and initial
profile construction are outside per-iteration timers and inside command wall
time. A short session may not amortize their cost.

Release build wall times were **19,803.9436 / 8278.2366 / 13,343.6316 ms**;
summed child-command wall times **9865.4185 / 8694.7665 / 9522.9332 ms**, including identity
setup, preparation, calibration and iterations. Some server startup, cleanup and
reporting are outside that sum. Each attempt removed **571,373,324 bytes** of
its own generated weights/credentials nonrecursively. Raw metrics and small
ignored logs remain. All attempts were generated on a dirty source tree before
the feature commit; source parent and measured binary/lock hashes are retained.

## Deterministic behavior trace and tests

[Logical-time trace](online-behavior-trace.json), generated by
[`online-trace`](../../crates/mesh-scheduler/examples/online-trace.rs), uses
illustrative costs and timestamps rather than hardware measurements. It asserts
adaptation after changing selected-job observations, holding a small predicted
gain, forcing away from an expired alternative, and rejecting all-expired costs.
Its `illustrative_elapsed_ms` values are synthetic inputs, not measured latencies.

Windows full validation passed: formatting, workspace build, **190 tests**, and
Clippy with warnings denied. Tests cover exact TTL, future/out-of-order samples,
capacity/isolation, absolute/relative margin boundaries, current eligibility,
profile mismatch, verifier failure rollback, no partial failed-lane feedback,
and authenticated process integration. An initial Windows sub-tick timestamp test
failed with duration-only future detection; explicit Instant ordering fixed it.
Clippy also rejected a nested conditional, which was collapsed before final checks.
Linux CI is reported through the associated PR.

```powershell
$env:RUSTUP_TOOLCHAIN='stable'
$env:CARGO_INCREMENTAL='0'
./benchmarks/scheduler.ps1 -Online -Iterations 20 -Trials 3
./benchmarks/summarize-online.ps1
cargo run --release -p mesh-scheduler --example online-trace --offline
```

With a paired service, `mesh-peer bench-adaptive ADDRESS --persistent --tls-cert
LOCAL.der --tls-key KEY.der --trust-cert REMOTE.der --iterations 20` uses defaults
TTL10000ms / absolute margin50us / relative margin500 basis points. Optional flags:
`--estimate-ttl-ms`, `--switch-margin-us`, `--switch-margin-bps`; bounds appear in
CLI help and are enforced before dialing. Both ends must agree on persistent
mode. Default DHT/inference placement, trust, leases and wire format are unchanged.
