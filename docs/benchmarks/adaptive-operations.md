# Cached faer/CSE selection with bounded preparation

Local Windows measurements, 2026-10-29 (final run2026-10-28T23:01UTC).
[Default observations](adaptive-operation-results.json),
[disabled control](adaptive-operation-disabled-results.json),
[deadline control](adaptive-operation-deadline-results.json),
[initial full-plan revision](adaptive-operation-initial-results.json).
PERF-076 in the [single index](performance-index.md) records setup and inference.
This is an authored-weight benchmark prototype, not the normal peer/model backend.

```text
cargo test -p mesh-model --example adaptive-operation-bench --features faer-cpu --locked
cargo run --release -p mesh-model --example adaptive-operation-bench --features faer-cpu --locked
cargo run --release -p mesh-model --example adaptive-operation-bench --features faer-cpu --locked -- --calibration-ms 0
```

Requires Rust1.98.1/faer0.24.4. Default calibration allowance100ms, accepted
finite0..1000ms;0 forces faer without sampling, plan building or calibration in
the selector. The benchmark still constructs a forced CSE comparator outside the
selector, including when disabled. Omit the command to stop the experiment;
no normal CLI option, persistent setting, background work or remote dispatch.
No checkpoint, quantization, cloud resources or hosted CI job is involved.

## Preparation versus hot dispatch

The factory owns immutable snapshots of the same expert's f32 matrices. It:

1. Samples at most192block occurrences, each up to32coefficients: at most24KiB
   logical coefficient reads. Keys compare full bits/length, input offset and
   gate/up versus nonlinear-down scope. It does not scan all weights to classify
   repetition. This is not a measured physical RAM-traffic bound.
2. If sample reuse is below25%, chooses faer without a CSE plan. Sampling can
   miss a profitable pattern or admit an unprofitable one; it is a performance
   filter, not proof about the entire model. Hash equality is checked exactly.
3. Otherwise builds the32-wide CSE plan. Require at least50% structurally reused
   dots and at most64MiB logical extra block/index/memo payload. The payload gate
   happens after construction; it is not a builder-scratch/RSS limit.
4. Checks four deterministic inputs against reference at fixed
   `1e-5 + 2e-4 * abs(reference)` tolerance, then runs three rotated ABBA/BAAB
   paired rounds, with1..32calls/window. CSE must beat faer by more than10% in
   every round. Invalid/incomplete/close/noisy timings choose faer.
5. Discards a rejected CSE plan and stores the selected function pointer.

`Prepared::execute` calls that pointer: no duplicate search, hash, clock,
calibration or policy mutation per token/call. Backend input validation and
numerical work still execute. Each CSE call has fresh intermediate values;
only the plan/choice persists. Immutable local ownership binds the choice to its
weights/shape; there is no external persisted-choice cache or peer-wide policy.

The calibration allowance limits admission of more synchronous calls. It cannot
preempt an ongoing kernel, and excludes prior native construction, sampling and
plan construction. A tiny positive budget fails closed to faer after plan
preparation; it is not a hard total-prepare time ceiling. Unexpected kernel/input
invariants still fail rather than silently replaying work. Calibration is not a
proof of numerical accuracy for all future inputs.

The elapsed calibration-phase field also includes choice/cleanup bookkeeping;
skipped cases can report nonzero elapsed time despite zero probes/timed calls.

## Executed behavior

Windows11Enterprise/i7-1355U,34,029,125,632bytes RAM, Rust1.98.1, default target
CPU and runtime-dispatched faer, one numerical thread. Nine authored SwiGLU cases:
input/hidden64/128,256/512,512/1024 with no forced repetition, partial gate/up
sharing, or repeated32-value pieces. Four held-out input vectors use shifts4..7,
disjoint from calibration0..3. All pass fixed reference tolerance; dispatch
matches its chosen backend bits. Choices remain unchanged across held-out/timing
calls. Five rotated rounds/four methods give180windows per mode,540 across
default/disabled/deadline controls; initial revision adds180historical windows.

Default selects faer for seven cases and CSE for the medium/large repeated-piece
cases. Small repeated pieces select faer because the measured margin is not
convincing in all three rounds. All three no-forced-repeat controls skip plan
construction. A medium partial-sharing sample gives48/192hits and admits a full
plan, but actual structural reuse is insufficient: it falls back to faer and
drops the plan. This false positive costs preparation, not wrong computation.

Selected final-run medians, milliseconds, five windows/method:

| Case | Selected | Faer direct | Auto dispatch | Selected function directly |
| --- | --- | ---: | ---: | ---: |
| 64/128, no forced repeats | faer | 0.006776 | 0.005187 | 0.005193 |
| 256/512, no forced repeats | faer | 0.059396 | 0.054483 | 0.058171 |
| 512/1024, no forced repeats | faer | 0.256900 | 0.232700 | 0.235668 |
| 256/512, repeated pieces | CSE | 0.067878 | 0.026518 | 0.031143 |
| 512/1024, repeated pieces | CSE | 0.290419 | 0.074110 | 0.067843 |

Do not interpret auto occasionally beating the identical direct backend as a
dispatch acceleration. Scheduling, CPU frequency, caches and background work
are uncontrolled; min/max windows are retained. These samples do not isolate a
stable nanosecond dispatch overhead or establish statistical equivalence.
They show bounded cold selection and no analysis in the hot execution code,
not a guarantee of the fastest backend for every later hardware/load state.

Final sampling26.3..134.2microseconds per expert across the observed cases.
No-repeat cases build no plan. Medium repeated setup: sampling0.0608ms,
plan2.6951ms, calibration9.6475ms. Large repeated setup: sampling0.0903ms,
plan8.1301ms, calibration12.7006ms. Native copied-weight setup is separate.
These costs must be amortized over repeated use; one-shot/short-session end-to-end
benefit is not established. The initial unconditional-plan revision paid up to
22.6916ms for a no-repeat case; its full raw data is retained. Different runs are
not a controlled cold speedup A/B. Initial source snapshots and intermediate
diagnostics remain local.

Both the faer representation and selected CSE representation are retained for
benchmark comparison; a forced comparator is separate again. Logical payloads
exclude source/other variants, construction maps/Vec metadata, activations,
allocator behavior and RSS. The reported64MiB gate is not a total memory bound.
Build10.269012s, default command2.237993s, disabled2.044971s, tiny-deadline2.142093s.

21target tests (eight selection tests plus13shared operation/reuse tests) pass,
along with307workspace tests and local fmt/build/default+faer Clippy. No hosted
validation has run for this increment. Disabling calibration and the tiny-deadline
control choose faer in all nine cases; disabled performs zero sampling/probes/plans.

## Production integration gates

The original harness remains benchmark-only. The later opt-in
[catalog API](runtime-adaptive-catalog.md) implements process-local decision/plan
retention and invalidation across decoded-weight eviction (ADR0053/PERF-077).
Validate real expert duplicate rates,
whole-model accuracy/routes and optimized end-to-end generation before adoption.
Decisions should eventually survive weight-cache eviction, keyed by authenticated
model/expert/weight identity, dtype/layout/shape/batch, CPU capabilities, thread
allowance and backend version. Otherwise repeated lazy loads could repay the
calibration cost. Cross-process persistent metadata/plans are not implemented.
The catalog resets its namespace on configuration changes and selects
synchronously on first use; future generation integration should prepare
outside the token path.
Production should also separate the chosen representation from comparison-only
weights. Normal engine defaults, storage budgets and peer protocols are unchanged.
