# First real pretrained expert/router validation

2026-10-24. This verifies an isolated real MoE expert and router on CPU. It does
not generate text or execute a whole Transformer/block. Architecture, license,
format and memory limits: [ADR0023](../adr/0023-bounded-checkpoint-matrices.md).
Central timing index: [PERF-032](performance-index.md#perf-032--real-olmoe-expert-and-router-import-2026-10-24).

Model: `allenai/OLMoE-1B-7B-0924`, revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`. Layer0 expert0, three SwiGLU
matrices and router [64,2048]. Stored BF16, executed F32 in both implementations.
Independent reference: existing PyTorch2.12.0+cpu, one thread, functional
linear/SiLU/softmax. Rust1.98.1, Windows11, Intel Core i7-1355U, host as PERF-030.
No VM/network inference was run for this component test.

|Artificial input|Maximum expert absolute error|Maximum route weight absolute error|Router selection|
|---|---:|---:|---|
|Zero|0|0|8/8 IDs match under explicit ascending-ID tie policy|
|Pattern|2.7939677238464355e-7|1.2665987014770508e-7|8/8 IDs match|
|Small|2.2118911147117615e-9|1.862645149230957e-9|8/8 IDs match|

Every one of6144expert output elements passed `abs_error <= 1e-5 + 1e-4*abs(ref)`;
all24route weights passed `1e-6 + 1e-4*abs(ref)`. Weights are promoted before
operations; this does not validate BF16 arithmetic kernels or lower-bit formats.
The chosen expert0 need not be selected by the nonzero input router. Its FFN is
tested independently; no full top8 block aggregation is claimed.

Source bundle12,845,664bytes; decoded payload25,690,112bytes. During import both
are resident, plus metadata/temporaries/framework/process overhead. Source bytes
and decoded f32 bytes have separate32MiB limits in the example; workspace1MiB.
Neither bound is total RAM/RSS. Bundle SHA256:
`65a80e7b1d52e4136034ff1deb5e3e58b0bfe5335e97b3485765e8e7f4393990`.

Reproduce on Windows with curl.exe, Python and PyTorch CPU available for this
development-only harness (none required by the Rust runtime):

```powershell
python benchmarks/olmoe-expert-oracle.py --output .local-lab/olmoe-real-6d84c485
cargo run -p mesh-model --example compare-checkpoint --release -- `
  .local-lab/olmoe-real-6d84c485/expert.safetensors `
  65a80e7b1d52e4136034ff1deb5e3e58b0bfe5335e97b3485765e8e7f4393990 `
  .local-lab/olmoe-real-6d84c485/oracle.json
```

Choose a new output directory for later reruns; existing evidence is preserved.
The command downloads model metadata and four bounded ranges, about13MB of
response payload overall. It does not download the approximately5GB shard.
Current network access is required only for this optional extraction step.
No global Python packages, drivers or VM/server configuration were changed.

Single release diagnostic run (not a statistically controlled benchmark):
loading41.4507ms, expert+router5.5165/5.1008/4.8536ms for zero/pattern/small.
Loading includes file read, SHA256, parser passes and decoded tensor materialization;
execution includes allocations, one expert and full router/top8, excluding loading,
JSON parsing and comparisons. Fixed order, no warmup campaign/RSS measurement,
shared host/cache/power state uncontrolled. Do not extrapolate tokens/s or compare
these probe times as a PyTorch speedup. Debug results and all range hashes/times
are retained in [structured evidence](olmoe-expert-results/summary.json).

Automatic tests use tiny authored files for F32/BF16, aggregate budgets, integrity,
malformed/truncated/overlapping data, unsupported types/shapes, NaN/Inf and file
limits. Default CI does not download weights or run PyTorch. The actual pretrained
comparison was executed locally using ignored artifacts, with summaries committed.

Final Windows checks passed: formatting, workspace build, **236workspace tests**
and all-target Clippy with `-D warnings`. The four importer tests are included.
Stage wall times0.8534766/31.683998/80.0134062/18.4511142seconds respectively
include Cargo/compiler/test harness overhead, not expert execution timings.
