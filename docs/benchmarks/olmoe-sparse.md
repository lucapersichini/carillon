# Real OLMoE top8 FFN aggregation

2026-10-24, Windows11/i7-1355U/Rust1.98.1, same host as PERF-032.
Checkpoint `allenai/OLMoE-1B-7B-0924` at
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`, Apache-2.0; layer0's sparse
MoE FFN sublayer only. Architecture/reference source/license inventory unchanged
from [ADR0023](../adr/0023-bounded-checkpoint-matrices.md). BF16 weights promoted
to F32 in both implementations; PyTorch2.12.0+cpu, one thread.

Rust and independent PyTorch functional operations agree for two artificial inputs:

|Input|Expert executions|Maximum aggregate absolute error|Maximum route weight error|
|---|---:|---:|---:|
|Pattern|8|3.91155481338501e-8|1.2665987014770508e-7|
|Small|8|9.458744898438454e-11|1.862645149230957e-9|

All4096output elements pass `error <= 1e-5 + 1e-4*abs(reference)` and all16route
weights pass `1e-6 + 1e-4*abs(reference)`; both top8ID sequences match. Unlike
the earlier expert0 trial, every selected expert is now actually executed and
included in its sample's weighted output. The64-way router uses full-softmax
probability mass, with no selected-weight renormalization. Accumulation is in
ascending expert ID; reports preserve route ranking separately.

Fourteen distinct experts cover these two inputs; their union is not a complete
64-expert bank. No embedding, attention, normalization, natural-token hidden state,
full Transformer, text generation or distributed gated execution was tested.
No capacity beyond one host is established. These results are component oracles.

Reproduce with Windows curl.exe and existing Python/PyTorch CPU for extraction:

```powershell
python benchmarks/olmoe-sparse-oracle.py --output .local-lab/olmoe-sparse-6d84c485
cargo run -p mesh-model --example compare-sparse-block --release -- `
  .local-lab/olmoe-sparse-6d84c485
python benchmarks/olmoe-sparse-faults.py `
  --oracle-directory .local-lab/olmoe-sparse-6d84c485 `
  --output .local-lab/olmoe-sparse-fault-harness
```

All output directories must be new. Extraction retrieves176,859,699response
payload bytes in119.4234243seconds summed sequential curl wall, including metadata
and router; not whole shards. Range byte positions/hashes are retained in
[structured results](olmoe-sparse-results/summary.json). Individual raw ranges
and derived bundles are both retained locally, so disk use exceeds downloaded
payload. No weights or signed redirect headers are committed. The Rust example
uses local files only, and production has no Python dependency.

One release diagnostic run, no statistical/warmup campaign:

|Input|Sparse wall ms|Nested load ms|Nested expert compute ms|Unattributed residual ms|
|---|---:|---:|---:|---:|
|Pattern|388.1445|324.0186|49.8351|14.2908|
|Small|354.2010|293.7939|48.4282|11.9789|

Router read/decode1.9477ms occurs once outside sample wall. Load covers file read,
digest verification, structural parsing, materialization and validation. Expert
compute covers checked SwiGLU allocations/operations, not loading. These nested
times are components of wall time and must not be added again. Residual includes
routing, aggregation, deallocation and instrumentation; no finer attribution.
Source files were just written/downloaded, OS cache/power/contention uncontrolled:
this is not an SSD-cold result or a network measurement. No tokens/s or universal
speedup claim. Release build7.69s is outside probe times. See PERF-033.

Per expert: source12,583,400bytes, decoded payload25,165,824bytes.
Router source262,376bytes and decoded524,288bytes. Sparse vector payload bound
17,536bytes; provider source and decoded limits32MiB each, provider workspace1MiB.
Only one expert is decoded per callback and released after execution. RSS, allocator
overhead, JSON metadata and Python/framework memory are unmeasured. This is local
sequential streaming without mmap, prefetch or decoded-weight caching.

Local file fault harness passes both cases: missing selected expert after the
first can execute, and tampered selected expert rejected by SHA256. Both exit1,
zero stdout, no partial aggregate, no10second watchdog termination. Initial probes
111.078/62.788ms, checked-in harness132.179/85.395ms (whole process); retain both,
do not interpret them as performance comparisons. These are file/provider faults,
not network disconnect/failover tests. Error logs are retained locally.

Four new automatic sparse tests cover selection/aggregation/normalization, expert
execution order, provider failure, invalid shape/nonfinite output and workspace
preflight, zero/all-expert/single-expert boundaries. Default CI uses authored tiny
fixtures, not pretrained downloads or PyTorch.

Final Windows validation passed: formatting, workspace build, **240tests**, and
all-target Clippy with `-D warnings`. Stage wall seconds0.9427696/2.1292811/
54.108861/2.7688755 include Cargo/test overhead and are separate from probe times.
