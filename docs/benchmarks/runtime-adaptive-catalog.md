# Adaptive catalog execution across weight eviction

PERF-077, 2026-10-29. Local Windows experiment on Intel Core i7-1355U,
34,029,125,632 bytes physical RAM; Rust 1.98.1, faer 0.24.4, release build,
one numerical thread, f32. No cloud, network or pretrained checkpoint.
Raw evidence: [JSON](runtime-adaptive-catalog-results.json). Source SHA-256 values
normalize line endings to LF and identify the measured Rust sources.

```sh
cargo run --release -p mesh-model --features faer-cpu --example catalog-adaptive-bench --locked -- NEW_FIXTURE_DIRECTORY
```

Use a new directory: the harness refuses an existing fixture path. It creates
two authored Safetensors experts with input256/hidden512 and repeated32-value
blocks, plus a router/catalog with file digests. Expert1 changes gate values;
the experts are not whole-weight duplicates. No downloads or automatic deletion.
One expert has1,572,864 decoded weight bytes. Actual `RealCatalog` loading,
checksum verification, decode, LRU and execution are exercised.

Three rounds alternate fixed-faer/adaptive policy order, for one-slot and two-slot
decoded caches:12records. Each record warms both experts, resets phase profiling,
then measures eight alternating invocations with varying input vectors. Selection
and initialization are outside the eight-call trace. OS file cache, power and
scheduling are uncontrolled; file reads are not cold physical SSD measurements.

|Decoded cache|Fixed faer trace, ms|Adaptive trace, ms|Observed interpretation|
|---|---:|---:|---|
|One expert|15.2965..16.1312|15.6927..16.0460|Eight reloads/evictions each; no consistent end-to-end benefit|
|Two experts|0.3175..0.3358|0.0896..0.0932|Eight cache hits each; repeated-block computation benefits here|

All12adaptive expert selections (two experts in each of six records) chose CSE.
Each adaptive trace reused its two decisions and plans across all eight calls,
including the one-slot weight evictions: zero extra selections/calibrations/builds.
Retained index/operation payload113,936bytes, separate from dense weights.
Cold selection for two experts14.9183..16.4240ms; initial plan building
0.9525..1.0214ms is INCLUDED in that value. Warmup including file loads and
first execution is detailed in raw data; adaptive19.0053..20.5616ms versus
fixed3.6204..3.7996ms. Short sessions can lose after paying setup.

With one slot, cache-access inclusive time14.8720..15.9003ms dominates the trace.
Read, SHA-256 and decode are nested phases, not additional wall time. Avoid adding
these counters or attributing the entire difference to SSD hardware. With two
slots there are no trace read/checksum/decode phases. This favorable authored
pattern establishes mechanics, not actual repetition rates, whole-model speed,
tokens/second or superiority over optimized pretrained-model runtimes.

All24,576 output values match the same authored fixed-faer catalog within
1e-5absolute+2e-4relative tolerance; maximum absolute difference
1.0477378964424133e-9. This is a backend comparison, not an independent model
oracle. Unit tests cover stale/corrupt reload rejection, independent decision/plan
eviction, budgets, configuration namespace/reset, fresh activations, disabled
behavior, routing/aggregation, invalid inputs and local error demotion.

Optional API and limits: [feature index](../optional-features.md),
[ADR0053](../adr/0053-catalog-adaptive-decision-lifetime.md).
Default CLI/full-generation/peer execution remains unchanged. Metadata is not
persisted across restart. Next: real-weight duplicate auditing in an authorized
cloud experiment, then controlled whole-model accuracy and amortization tests.

Local verification passed:307workspace tests,63faer library tests and14example
tests; fmt, workspace build/default Clippy, combined model CPU/tokenizer Clippy
and peer faer all-target Clippy. Exact clocks are in raw evidence and PERF-077.
Initial fixture assertion and Clippy style failures are preserved in that entry.
Hosted CI has not run for this increment; no cloud resources were started.
