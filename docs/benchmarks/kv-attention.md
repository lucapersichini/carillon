# CPU K/V reuse on the first real attention layer

2026-10-25. [ADR0028](../adr/0028-bounded-kv-attention-sessions.md) adds bounded
attention sessions. This is incremental attention on supplied token inputs,
not complete autoregressive generation or a distributed decoder.

Reuse the pinned Apache-2.0 OLMoE weights, selected embedding rows and independent
PyTorch oracle from [the natural first-layer experiment](olmoe-natural.md):
revision `6d84c48581ece794365f2b8e9cfb043c68ade9c5`,2048 hidden,16Q/KV heads,
128 head dimension, ordinary RoPE, BF16 source promoted to F32. No download or
Python execution is needed to run this Rust follow-up against existing artifacts.

## Executed result

For both5/8-token sequences, tokenwise appends and a two-token initial chunk
followed by single-token appends match **every** saved PyTorch attention output.
Maximum attention error8.940696716308594e-8. The incremental result then passes
residual/postnorm comparison and supplies the actual Rust cached-path last state
to real top8 expert routing/execution. Maximum aggregate error9.685754776000977e-8,
with identical eight-expert route order. The tolerance remains2e-5+2e-4*abs(reference).
This checks cached-prefix correctness and the actual expert input boundary.

One warmup per method, then3 measured trials per sequence, alternating which
method runs first. Baseline executes full attention for prefixes1..N, retaining
only each prefix's last output. Cached method appends one token at a time.
Both produce N output rows on the same already-loaded weights, CPU F32 scalar
reference. The supplied future tokens are fixed; this is a controlled repeated
prefix workload, not a language-generation latency measurement.

| Tokens | Repeated-prefix mean ms | Cached append mean ms | Fixed K/V payload |
| --- | ---: | ---: | ---: |
|5|136.5459333|42.4699333|81,920 bytes|
|8|428.1343|92.0963|131,072 bytes|

[All samples/comparisons](kv-attention-results/report.json),
[environment](kv-attention-results/environment.json).
Measured intervals include append/forward validation, numerical allocations,
arithmetic and copying returned rows into pre-reserved result storage. They
exclude input/prefix construction, JSON/comparison, weight loading and cache
construction, which is timed separately:0.0125..0.0349ms in the measured trials.
Cache payload remains fixed after each append. The one mixed-chunk check takes
42.4059/123.3735ms, with initialization0.0154/0.0707ms, one sample each; it is
correctness evidence, not a better chunk-size policy.

Windows11, i7-1355U/12 logical processors, about32GiB RAM, Rust1.98.1, CPU-only.
Thermal/power state and background activity are uncontrolled. This small batch
observes lower cost than repeatedly recomputing prefixes; it does **not** show
an optimized-kernel, complete-model, network or VM speedup. Single full prefill
is a different timing/workload boundary. OS page cache and RSS are unmeasured.

Five new unit tests cover MHA/GQA and Q/K norms, tokenwise/mixed/full chunks,
capacity and workspace admission, context beyond the128-token chunk limit,
final-output numeric failure without partial commit, reset and independent
sessions. The first focused test run passes all11 prefill/cache tests; Clippy
rejects an unused helper argument, removed before the real-weight measurement.
The focused compile takes2.69s, first corrected release compile3.61s; these are
development costs, separate from inference. Remaining checks are recorded in
[validation](kv-attention-results/validation.json) and PERF-041.

## Reproduce

Use the previously extracted trusted local natural oracle:

```powershell
cargo run -p mesh-model --release --example compare-first-layer --locked -- .local-lab/natural-VERIFIED --kv-check
```

Omit `--kv-check` to retain the original full-sequence check and skip cache
construction/measurements. It is an example-only option, not a mesh-cli/peer
switch. At most32 tokens per sequence in this example;1MiB per cache and append
workspace admission. The library supports session capacity up to4096 and chunks
up to128, bounded by configured context and supplied budgets. The example stores
input prefixes for timing preparation outside those per-call budgets.

Persistent payload and scratch are **not RSS limits**. For this checkpoint's
geometry,4096 positions calculate to64MiB F32 K/V **per layer**;16 layers would
calculate to1GiB before weights, scratch, outputs and runtime overhead. These
are arithmetic estimates, not measured full-model residency. GQA reduces KV
width when applicable; this checkpoint has equal Q/KV head counts.

Local Windows VMs remain available for later integrated runtime tests. They were
not restarted for this numerical-only change; no transport, driver, host network
or cloud changes occur. Next complete per-token FFN/final residual and a bounded
decoder adapter before measuring full-model/distributed generation or capacity.
