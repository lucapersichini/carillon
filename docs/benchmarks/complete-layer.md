# One complete real MoE decoder layer on every supplied token

2026-10-25. [ADR0029](../adr/0029-complete-moe-layer.md) adds input norm,
attention, first residual, post-attention norm, routing/FFN for every token and
final residual. Prior experiments stopped at the last token's FFN component.
This is the first complete **single layer**, not complete language-model inference.

The pinned Apache-2.0 checkpoint remains `allenai/OLMoE-1B-7B-0924`, revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`. Hidden2048, expert intermediate1024,
64-expert router, top8/full-bank softmax,16Q/KV heads, RoPE theta10000. Source
BF16 matrices are promoted to F32, pure Rust CPU reference arithmetic.

## Correctness and failure behavior

The5/8-token sequences from [the natural-attention oracle](olmoe-natural.md)
need104 expert calls per evaluation of both sequences, involving41 of64 experts.
The new PyTorch oracle reuses independently computed first-attention residuals
and postnorm states, routes every token over the full64-way router, evaluates
selected experts and adds the final residual. Existing expert bundles are
checksum-verified and reused; only21 missing experts are fetched using exact
bounded HTTPS ranges from the pinned checkpoint. No complete checkpoint is fetched.

The Rust example computes the entire upstream path from token embeddings itself.
Full, tokenwise and mixed (initial two tokens, then singles) execution all match
the final saved PyTorch output on every token. Each mode also checks the exact
ascending selected expert dispatch list per token. Across three modes and two
sequences:79,872 checked output values and312 expert invocations. Largest final
error4.76837158203125e-7; tolerance2e-5+2e-4*abs(reference). No model-generated
tokens or multi-layer state are part of this test.

Five new unit tests add an independent analytic residual/FFN formula, full versus
chunked execution, constructor/admission checks, invalid expert outputs and
numeric overflow. A late provider failure after earlier tokens have executed
does not advance K/V/position. The engine's new `append_with` calls a fallible
downstream completion before committing cache state. This rolls back cache only:
provider work/logging/loads already performed are not undone, retried or credited
as verified useful remote contribution. Multiple layers' caches are not yet a
single transaction.

## Measurements and interpretation

[Initial raw run](complete-layer-results/initial.json),
[phase-instrumented run](complete-layer-results/profiled.json),
[preparation](complete-layer-results/preparation.json),
[environment](complete-layer-results/environment.json),
[checks](complete-layer-results/validation.json).

One diagnostic sample per mode/sequence, in fixed order full→tokenwise→mixed.
Full mode creates no K/V cache. Cached modes allocate81,920/131,072 persistent
payload bytes, with initialization timed separately. Input embeddings/component
initialization and comparisons are outside mode walls. Mode walls include
normalization, attention, routing, source read/hash/parse/decode, FFN compute,
residuals and result construction. Incremental walls also include chunk copies.
Provider load and execution counters are nested inside these walls, not additive
campaign phases. Load includes checked snapshot/decoding and expert construction;
execution includes the CPU FFN call. Destruction/remaining orchestration are not
separately attributed.

The provider deliberately streams one decoded expert per invocation with no
decoded expert cache. Repeated reads, integrity checks and conversion can be
expensive; these results do not attribute all loading cost to physical SSD I/O.
OS page cache, thermal/power state and background activity are uncontrolled.
Do not claim a mode speedup or compare these walls to the earlier attention-only
experiment. The instrumented rerun changes diagnostic overhead and conditions;
the initial run is retained, not treated as an A/B control.

| Tokens/mode | Wall ms | Nested provider load ms | Nested FFN execution ms |
| --- | ---: | ---: | ---: |
|5/full|3070.4135|2286.0355|491.5617|
|5/tokenwise|2812.1031|2144.6292|432.7556|
|5/mixed|2967.3788|2234.1728|464.2579|
|8/full|5730.2662|4377.1187|845.8562|
|8/tokenwise|5263.3695|4020.8211|812.0736|
|8/mixed|4509.9170|3511.3170|652.2888|

Initial component loading182.5571ms is separate. In this streamed provider,
measured source/loading work exceeds FFN execution; it motivates testing the
existing decoded expert cache in this adapter. It does not isolate disk,
hashing and conversion individually. There is no cache A/B experiment here.

The oracle campaign takes170.9579494s, with168.3315670s inside HTTP fetch calls
and264,241,152 new weight bytes (252MiB). Those times overlap. Existing verified
bundles and attention artifacts are copied locally; extracted bundles and raw
parts consume additional ignored disk storage. The extractor admits at most
384MiB of new expert weight ranges for a campaign, at most64 demanded experts,
two sequences and at most32 tokens each. Production runtime requires no Python.

Example budgets: source bundle33MiB, decoded attention64MiB, one decoded expert
24MiB, provider FFN workspace1MiB, layer workspace4MiB and persistent K/V1MiB.
These are separate payload bounds, **not aggregate process RSS limits**. Caller
inputs, weights, JSON/source snapshots, provider allocations and allocator
overhead must also fit. Layer workspace uses a conservative attention bound plus
six retained row-tensor payloads and sparse-dispatch workspace. Reset retains K/V
allocation; no secure-erasure claim. RSS is unmeasured.

The first focused compile takes4.93s and all five layer tests pass. Initial
Clippy rejects constant-size `chunks_exact(2)` in a test; switching to `as_chunks`
passes before real validation. First release build11.80s finishes before oracle
preparation, so execution is deferred until producer completion. A transient
Windows sandbox process-launch sharing error occurs on a read/check command;
the command is retried successfully without changing model/runtime behavior.
All required local checks pass; their exact costs are indexed in PERF-042.

## Reproduce on Windows

Requires an existing trusted natural oracle directory from the earlier extractor;
optional `--reuse` can supply the earlier sparse oracle to reduce downloads.
The development extractor needs Python/PyTorch CPU and curl.exe, with no new
tokenizer install. Output directory must be new; failed/partial progress remains.

```powershell
python benchmarks/olmoe-layer-oracle.py --source .local-lab/natural-VERIFIED --reuse .local-lab/sparse-VERIFIED --output .local-lab/layer-NEW
cargo run -p mesh-model --release --example compare-decoder-layer --locked -- .local-lab/layer-NEW
```

Run the extractor to completion first. Local oracle manifests are trusted
development inputs, not peer-supplied model code or paths. Weights, raw activation
vectors and redirect headers stay ignored; published reports contain aggregate
errors, counts, generic Windows metadata and timing only.

No VM, host driver/network, shared remote host or cloud changes are needed for
this numerical increment. Existing authenticated expert transports are unchanged.
Next connect several complete layers with synchronized/invalidation-aware cache
state and explicit aggregate admission, then final norm/head and Rust tokenization.
Complete autoregressive generation, physical-LAN model capacity and public P2P
cooperation remain unimplemented.
