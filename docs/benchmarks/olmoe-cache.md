# Real-expert decoded-cache evaluation

2026-10-24, Windows11/Intel Core i7-1355U/Rust1.98.1, same pretrained OLMoE
revision/precision/reference as [PERF-033](olmoe-sparse.md). No new checkpoint
download or PyTorch run was needed: every result is compared with the saved
independent oracle. Central index: PERF-034. [Raw runs and summary](olmoe-cache-results/summary.json).

Each process executes pattern/small four times (8inferences,64expert calls).
The14distinct real experts are those selected by this fixed artificial trace.
Three fresh-process trials rotate streaming/96MiB/336MiB order. Decoded caches
start empty each process; this does not make OS file cache or physical SSD cold.
Later repeats1..3 constitute the matched repeated portion (6samples/process).

|Variant|All24samples mean ms|Repeated18samples mean ms|Hits/misses per process|Evictions|Peak decoded payload|
|---|---:|---:|---|---:|---:|
|Streaming|355.1401|351.3841|Cache disabled;64loads|0cache entries|Not a cache measurement|
|96MiB LRU|379.6484|404.5374|0/64|60|96MiB|
|336MiB LRU|127.7541|50.8793|50/14|0|336MiB|

The336MiB cache fits the entire14-expert trace: after the first two inferences,
all48subsequent expert calls per process are hits with zero source reads. First
pass has14misses and2hits. Expert-bundle source payload read per process falls from
805,337,600bytes to176,167,600bytes. These are application file reads, not measured
physical disk traffic. Same model/math/backend; the benefit is decoded-weight reuse.

The96MiB cache holds four experts and thrashes under this access order. It avoids
no loads and its aggregate means regress; trial2's repeated mean298.2968ms is
slightly below streaming301.1306ms. Do not attribute all differences to LRU
overhead. Ambient cache/power/contention remain uncontrolled; no significance or
universal speedup is established. Streaming repeated trial means301.13..416.23ms,
336MiB40.64..69.33ms show substantial variation. About6.9x repeated-portion mean
ratio applies only to this fixed trace and capacity, not tokens/s or a full model.

All147,456aggregate output elements and576route weights passed the existing
tolerances; maximum aggregate absolute error3.91155481338501e-8. Payload peaks
stay within each budget. No activations/results are cached, only expert weights.
Changing inputs can miss; this is not result memoization or a natural text trace.

Reproduce using the existing ignored oracle directory from PERF-033:

```powershell
cargo build -p mesh-model --example compare-sparse-block --release
python benchmarks/olmoe-cache.py `
  --oracle-directory .local-lab/olmoe-sparse-6d84c485 `
  --output .local-lab/olmoe-cache-20261024
```

Output must be new. The harness uses standard-library Python, a60second watchdog
per process, no network/PyTorch. For one explicit run:

```powershell
cargo run -p mesh-model --example compare-sparse-block --release -- `
  .local-lab/olmoe-sparse-6d84c485 --cache-mib 336 --repeats 4
```

Omit the flags (or `--cache-mib 0`) for previous streaming behavior and one pass.
Cache maximum512MiB; repeat count1..16. These are example options, not mesh-peer
or mesh-cli switches. JSON `load_ms` now means acquisition including key/lookup
and source verification/decoding on misses; hits report `source_bytes:0` and
`cache_hit:true`. Sample wall contains nested acquisition/expert phases, routing,
aggregation and release/instrumentation. Do not add nested counters to wall again.

Budget includes decoded weights only. Source buffers can add up to32MiB during
a miss, plus router/input/workspace, metadata/allocator/process overhead. No RSS
or process-wide hard RAM quota was measured. The borrow-based cache has no escaped
weight handles, parallel cache access or prefetch. See [ADR0025](../adr/0025-decoded-real-expert-cache.md).
Hits reuse a verified snapshot; disk corruption is checked on a subsequent load,
not every hit. No new trust policy or peer protocol is enabled.

Tests cover LRU refresh/eviction, budget rejection before loader invocation,
failed/misdeclared loads and recovery, entry count, changed content/selection
keys and distinct snapshots of the same expert ID. Default CI uses tiny authored
weights; real checkpoints remain ignored and the benchmark is opt-in.

Final Windows checks (fmt, build, workspace tests, all-target Clippy) passed;
244tests passed. Stage wall seconds0.9376464/1.8634433/55.9808392/2.1208085 respectively, outside
probe times; raw outcomes are in the summary.
