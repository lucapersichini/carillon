# Decoded expert cache on a real two-layer trace

This opt-in development comparison reuses the exact pinned OLMoE bundles and
independent PyTorch oracle from [the two-layer experiment](decoder-stack.md).
It changes only the local expert provider's decoded-weight retention. No new
weights, download, production backend, transport, guest or cloud resource is
required. Ordinary CLI and the default example remain unchanged.

```powershell
cargo run -p mesh-model --example compare-decoder-stack --release --locked -- .local-lab/olmoe-stack-20261025 --cache-bench
```

Omit `--cache-bench` for the existing full/tokenwise/mixed/failure comparison.
Unknown trailing arguments or additional arguments are rejected. Preparation
uses the earlier trusted fixtures; the Rust benchmark itself needs no Python,
network, driver or administrator privilege. Drop the process to release owned
cache vectors; this does not promise immediate allocator/OS memory reclamation
or secure erasure. Cached activations/weights remain privacy-sensitive RAM data.

## Matched experiment

Four variants: streamed source loading at every invocation, and the existing
single-owner `GatedExpertCache` with 2, 8 or 35 entries. Each known decoded
expert occupies 24MiB: declared decoded-weight budgets are 48, 192 and 840MiB.
These values are fixed for this experiment, not general model estimates or new
runtime defaults. All variants run the same three supplied tokens through the
first two distinct pretrained layers, one token per append, top8 per layer.

Four trials cyclically rotate the variant order so each appears once in every
slot. Each variant starts with a fresh decoded cache and runs `empty`, then
`replay` while retaining that cache. Both phases create fresh K/V sessions;
the replay is an identical prompt trace, not continuation of generated text.
The streamed variant also runs both phases. `empty` means decoded-cache empty,
**not** flushed Windows file cache, cold SSD or a fresh process. All 32 inference
runs share the same process, immutable attention/router weights and fixed input.
Power, background activity and file cache are not controlled. Four samples per
variant/phase support this workload comparison, not a universal speedup claim.

Cache keys bind expert ID, the expected verified bundle SHA256 and ordered
layer-qualified tensor names. Misses use the same source decoder as streaming;
hits reuse immutable verified memory without rereading disk. A file changed
after insertion does not mutate a cached snapshot; recreate/change the key to
refresh. No expert handles escape cache accounting. Per-layer route inventories,
final K/V positions and every output against PyTorch are checked on every run.
Cache metrics and loader invocations must agree and stay within the budget;
the full-fit replay must perform zero source loads and 48 hits.

## Timing and resource boundaries

`wall_ms` covers token chunk construction, attention, routing, provider and final
aggregation. Immutable component initialization, key construction, K/V creation,
decoded-cache creation, comparison and final cache destruction are excluded and
initialization costs are separately reported. `provider_prepare_ms` includes
lookup/eviction/source read/hash/parse/BF16-to-F32 decode/insertion as applicable.
`source_load_ms` is nested inside preparation; expert execution is separately
timed inside wall. Do not add nested times to wall. Streamed expert destruction
is included in wall but outside the named prepare/compute phases.

The decoded budget excludes source snapshots, loader scratch, input/activation,
K/V, attention/router weights, metadata/allocator overhead and process RSS.
The stack still uses its separate 8MiB scratch and 1MiB K/V admission. Cache
peak payload is observed through accounting, not a process-memory measurement.
No concurrency, prefetch, mmap, alternative eviction policy or new quantization.

Sanitized evidence and interpretation are indexed as **PERF-044** in
[the single performance index](performance-index.md). Retain constrained-cache
results even when they do not help. Next work must preserve explicit resource
admission and measure new traces before making production cache policy choices.
