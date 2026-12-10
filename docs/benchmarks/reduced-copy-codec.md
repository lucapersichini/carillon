# Reduced-copy v2 codec experiment

Windows26300, i7-1355U,34,029,125,632bytes RAM, Rust1.98.1 release, one affinity
bit and BelowNormal priority. Frequency, temperature and background load are
uncontrolled. No network, TLS, inference or SSD loading is timed.

Reproduce: `./benchmarks/codec.ps1`, then `./benchmarks/summarize-codec.ps1`.
[Raw history](codec-results.json), [initial summary](codec-summary-initial.json),
[repeated-call summary](codec-summary.json). Source base ed283e9 with this PR's
uncommitted changes. Hardware, hashes, builds, failures and sampled process RSS
are recorded; copied executables removed. Old encoder source is frozen from
ed283e9 in `crates/mesh-protocol/examples/support/legacy.rs` (imports adapted),
compiled with the same toolchain. Production does not use that fixture.

Compare old encoding, fresh single-buffer encoding, warmed reused encoding,
current owned read and reused read. Owned read is the allocating current wrapper,
not a frozen historical decoder. Three message kinds (Execute/Output/two-expert
Batch) have32/1024/32768 finite values including signed zero. Batch32768 reaches
the65536-float response bound. Unit tests cover65536-element single messages and
all opcodes. Wire and decoded equality are checked before sampling.

Each of45 candidates has200 samples (five trials of40), rotating candidate order,
with prewarm each trial. A separate instrumented binary counts eight single calls
per candidate. Timing binary contains no counting allocator. All row output is
buffered until completion. Timers include execution/result drop, exclude inputs,
validation, initialization, prewarming, formatting and printing. Initial buffer
growth is excluded from steady-state reuse figures.

Attempt0 times individual calls; small Execute/reused encoding had105/200 zero
samples, below clock resolution. Attempt1 measures groups of64 calls and divides
time by64; no samples are zero. Reported percentiles are **group-average per-call
times, not individual call tails**. Do not pool attempts or attribute differences
to the method change. Full trial means, p50/p95/max and zero counts are retained.
Workspace tests ended20:58:51UTC, before attempt1 started20:59:13UTC.

Attempt1 mean microseconds per call, amortized over64 calls:

|Floats|Kind|Old encode|Single encode|Reused encode|Owned read|Reused read|
|---|---|---:|---:|---:|---:|---:|
|32|Execute|0.4102|0.0929|0.0444|0.1649|0.1126|
|32|Output|0.3701|0.0733|0.0384|0.1324|0.0996|
|32|Batch|0.3695|0.0795|0.0754|0.1890|0.1458|
|1024|Execute|1.7682|1.0232|0.9276|1.3805|1.0874|
|1024|Output|2.1758|1.0920|0.9211|1.0734|1.0331|
|1024|Batch|2.2766|0.9745|0.9225|1.1429|1.0695|
|32768|Execute|62.0912|36.5000|34.4391|46.0361|39.7820|
|32768|Output|74.4690|32.9398|32.8595|44.0432|40.0392|
|32768|Batch|58.8141|32.4512|33.4185|45.6507|38.8746|

Large batch reused encoding is about3% slower than fresh single-buffer in this
attempt. Large Execute/reused encoding max230.2312us versus mean34.4391us;
medium owned-read max53.5547us versus mean1.3805us. Outliers are retained, no
significance or universal speedup claimed. Frequency/cache/allocator effects are
not isolated. Do not add these CPU savings to prior routed measurements.

Allocation profiles agree across attempts and all eight samples: old encoding
2allocations+5..15reallocations; single-buffer1+0; warmed reuse0+0. Owned Execute/
Output reads2→1allocations with reuse; Batch3→2, because IDs and tensors remain
owned. New encoder/reads have no alloc_zeroed/realloc calls. GlobalAlloc counts
exclude native/OS allocations; requested bytes are cumulative, not live/peak RAM.
Execute1024 requested encoding bytes old/single/reused16196/4187/0; read owned/
reused8279/4096. Endian conversion, decoded vectors and TLS/kernel copies remain.

Harness walls about5597.99/13162.87ms. Nested build latency/counter times
1385.9142/1078.6537 and769.5541/756.1201ms, already included in those walls.
Attempt1 latency/allocation process walls8765.9026/100.4255ms, sampled whole-process
working sets6934528/3661824bytes; these are not per-candidate peaks. Group repetition
means more work, not a harness slowdown. Raw JSON retains full precision.
[Development costs](codec-validation.json) preserve the initial import compile
failure and sandbox CIM denial; neither produced benchmark samples.

Adopt single-buffer encoding and bounded TCP/TLS scratch; routed A/B remains
pending.227 workspace tests pass, including authenticated and independent-process
tests. Dedicated allocator example test and Clippy are required separately.
See [ADR0020](../adr/0020-single-buffer-v2-codec.md) and PERF-026 in the canonical
[performance index](performance-index.md). Next mmap-compatible immutable storage,
Candle CPU and real-model validation remain separate increments.
