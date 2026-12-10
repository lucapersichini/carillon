# CPU workspace reuse and limited operator fusion

2026-10-23, Windows 10.0.26300, i7-1355U (10 cores/12 logical), 34,029,125,632
bytes reported RAM, Rust1.98.1, matrixmultiply0.3.10, f32. Storage inventory is in
the raw report; this in-memory test performs no SSD inference. One process pinned
to affinity bit0, BelowNormal priority; CPU frequency, temperature and competing
host work were not controlled. These are synthetic CPU results, not LAN or LLM
performance claims.

Run `./benchmarks/workspace.ps1 -Iterations 20 -Trials 5` on Windows. The script
builds separate release executables with and without `bench-allocation-metrics`.
It records hashes, hardware, source base/dirty state, build logs, failures and
whole-process sampled RSS, and removes its copied executables. Run
`./benchmarks/summarize-workspace.ps1 -AttemptIndex 1` to validate and summarize.

[Raw history](workspace-results.json), [initial summary](workspace-summary-initial.json)
and [buffered summary](workspace-summary.json) retain both completed attempts.
The source base was309313a with the changes in this PR uncommitted. Each attempt
has three shapes,16 experts/top-k2/seed42, eight varying precomputed inputs,
three backends and three execution modes. All eight inputs are verified before
timing: exact equality to the same backend's owned result and tolerance
`1e-6 + 1e-4 * max(abs(a), abs(b))` against reference. Maximum observed absolute
error across backends is6.4074993e-7. Unit tests also use odd dimensions.

Each candidate has100 timed calls (five trials of20), plus eight separately
instrumented allocation calls. All candidates receive the same input each
iteration; candidate order rotates by trial/iteration. Prewarming all eight
inputs precedes each trial. Timers cover inference and owned-result drop, exclude
model/workspace initialization, input generation, correctness validation, formatting
and output. Attempt0 nevertheless emitted JSON between calls. Attempt1 buffers
typed rows and emits them after all trials, removing intervening output work.
Do not pool the attempts: this is a collection-method change, not a controlled
demonstration that output caused the observed variation.

Mean microseconds, owned / reused workspace / fused:

| Shape input/hidden | Backend | Attempt0 | Attempt1 buffered |
|---|---|---|---|
|32/128|reference|6.630 /5.498 /5.299|7.007 /6.433 /6.358|
|32/128|blocked|8.041 /6.879 /7.023|9.730 /80.495 /8.983|
|32/128|matrixmultiply|8.669 /7.545 /7.590|9.736 /8.704 /8.703|
|256/1024|reference|508.986 /503.301 /518.365|579.406 /489.095 /551.003|
|256/1024|blocked|411.689 /382.376 /506.117|465.494 /582.297 /394.410|
|256/1024|matrixmultiply|662.556 /640.752 /534.964|475.945 /436.670 /459.741|
|1024/4096|reference|8898.856 /9048.422 /8659.060|9073.134 /8958.936 /9194.025|
|1024/4096|blocked|6776.324 /7517.579 /7383.474|6456.205 /6967.440 /7167.327|
|1024/4096|matrixmultiply|9557.146 /8980.268 /8984.247|9745.131 /9416.511 /9075.242|

Retain outliers: buffered small blocked/workspace max7131.1us, p9516.5us;
medium max11099.8us, p95469.2us. Means can exceed p95. Both attempts regress
large blocked/workspace and fused versus owned. Summaries include p50/p95 and
each trial's mean. No outlier removal, statistical significance, causal diagnosis
or universal speedup is claimed. Fusion remains opt-in.

Allocation profiles agree across both attempts and all eight sampled inputs:

|Backend|Owned allocations|Workspace/fused allocations|Requested bytes owned, small/medium/large|Workspace/fused bytes|
|---|---|---|---|---|
|reference/blocked|6|0|1664 /11520 /45312|0 /0 /0|
|matrixmultiply|10|4|61056 /306432 /340224|59392 /294912 /294912|

Zero alloc_zeroed/realloc calls in these profiles. Counter observes Rust
GlobalAlloc calls, including deallocation, not native malloc/stack/OS allocations.
Requested bytes are cumulative requests, not peak/live memory. Matrixmultiply
still allocates internal packing buffers; cached0.3.10 source `src/aligned_alloc.rs`
and `src/packing.rs` explain this mechanism. Its kernels/precision are unchanged.
The timing executable contains no counting allocator. Instrumented execution time
is deliberately not compared. Workspace vector payload is1024/6400/24832 bytes,
separate from weights and backend packing. Whole-process RSS is sampled every20ms
and cannot establish per-mode memory peaks; raw process metadata reports it.

Attempt0/1 whole harness walls20872.8612/19537.1401ms include builds, startup,
validation, warmup, sampling and cleanup. Nested latency/allocation build times
are1447.6244/1462.2457ms and900.3286/883.9918ms, respectively; do not add these to
harness walls. Model and workspace initialization are separately reported per
process, not included in per-call figures. Earlier development Clippy failed on
an unused example import (tool wall2.7944027s); the import was removed before
successful checks. That development delay is not benchmark execution overhead.

Decision: allocation reuse works for these workloads. Latency does not justify
changing defaults. Re-measure on quiet, sustained-frequency LAN machines and real
model shapes before integration in peer execution. Network codec, mmap, Candle,
quantization, actual batch sizes and real Transformer execution remain separate
experiments. See [ADR0019](../adr/0019-caller-owned-cpu-workspaces.md) and PERF-025
in the [canonical cost index](performance-index.md).
