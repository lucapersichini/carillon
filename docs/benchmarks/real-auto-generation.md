# PERF-085: original BF16 Auto on complete OLMoE generation

Status: verified cloud CPU experiment, 2026-10-29. Both attempts' resources and
temporary execution role are verified deleted. No new campaign remains active.

## Same real model, different expert backend

Checkpoint: `allenai/OLMoE-1B-7B-0924`, revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`, original BF16, Apache-2.0.
All 16 Transformer layers, embeddings, attention, normalization, KV cache,
output head and autoregressive feedback execute. Catalog: 1,024 experts,
top-8 per layer, expert input 2,048/hidden 1,024. The samples activate 844
distinct layer/expert pairs; sparse execution does not activate every expert.

This compares three executions of the **same checkpoint**, not different
models. Native reference uses serial Rust numerical controls. Faer uses faer
for dense projections and experts. Auto uses the **same faer dense projections**
and original-BF16 AVX2/FMA expert kernels with f32 activations/accumulation.
No weight rounding, retraining, new low-bit quantization or GPU is involved.

One dedicated 4 vCPU / 32 GiB (Intel Xeon Platinum 8375C) (4 vCPU/32 GiB configuration), Intel Xeon Platinum
8375C, Linux; native processes pinned to one logical CPU. Rust 1.98.1,
faer 0.24.4, static x86-64 musl executable, runtime CPU dispatch. This is not
the maximum performance of all four vCPUs and is not distributed inference.
All model/oracle downloads and numerical work occur on cloud. Only a roughly
4.15 MB compressed code/binary archive uploads from the developer PC.

## Correctness

Three prompts, two rounds with rotated and mirrored backend order: 18 timed
generations. Three additional profiled generations are analyzed separately.
Every generation emits four tokens. Native controls preserve exact selected
routes and greedy IDs; all logits meet the historical fixed tolerance.

An independent handwritten PyTorch 2.5.1+cpu full-prefix implementation reads
the pinned original shards and recomputes all model components without Rust
KV reuse. All **21 samples / 84 predictions / 4,225,536 logit comparisons** pass
`1e-4 + 2e-4*abs(gold)`, with exact greedy IDs. Maximum absolute error:
`4.00543212890625e-5`. Three unique four-step gold runs (12 unique gold
predictions) are reused across modes/repetitions; these are not 84 separate
independent generations. Gold uses four Torch threads and a different prefix
strategy; its runtime is not a comparable performance baseline. It is not the
official Transformers model implementation.

## Measured generation times

Six unprofiled samples per mode, three prompts times two repetitions; four
generated tokens per sample. Generation wall excludes roughly 2.40–2.45 s
initialization, but includes prefill, session work and logit observer overhead.
Medians across these mixed short prompts are descriptive; paired ratios are
the primary comparison. OS page-cache state is not controlled.

| Mode | Median four-token wall | Observed range | Median tokens/s including prefill |
|---|---:|---:|---:|
| Serial reference | 35.862 s | 31.941–38.882 s | 0.112 |
| Faer experts + faer dense | 27.808 s | 24.851–29.772 s | 0.144 |
| Auto BF16 experts + faer dense | 19.659 s | 17.921–20.789 s | 0.203 |

Auto is favorable in **all six matched comparisons**, with faer/Auto ratios
1.372–1.438, approximately 27–30% less generation time. This supports the
existing managed local Auto default for this checkpoint/hardware/workload.
It does not establish universal speedup, sustained decode throughput, a fully
optimized multicore baseline, multi-user scalability or a 20-node result.
Throughput remains far below the interactive target of 10–20 tokens/s.

The cloud experiment retains explicit backend controls and its historical
reference default. The managed local API already defaults to Auto; no new
runtime opt-in is needed there. Remote Auto remains rejected until worker
policy integration and independent distributed validation are complete.

## Where the time goes

Separate profiled prompt-0 samples; seconds per four-token generation:

| Clock | Faer | Auto BF16 |
|---|---:|---:|
| Native wall | 27.698 | 19.620 |
| Expert cache access, inclusive | 25.476 | 18.070 |
| ↳ Source reads | 4.302 | 4.164 |
| ↳ SHA-256 | 7.874 | 7.658 |
| ↳ Structure validation | 0.016 | 0.015 |
| ↳ Weight decoding/import | 12.587 | 5.778 |
| Expert numerical compute | 1.654 | 0.983 |

The read/hash/validation/decode rows are nested inside cache access. Do not
add them to that inclusive row. Profiled and unprofiled clocks are separate.
Remaining wall includes dense work and orchestration; it is not a separately
instrumented attention clock. Source-read time does not identify physical SSD
time because OS caching is uncontrolled.

The dominant remaining cost is weight lifecycle, not just expert arithmetic.
Auto reduces import work substantially, with a smaller compute improvement.
Rehashing and reloading persist. This motivates a controlled RAM-budget sweep,
then verified immutable-storage reuse/mapping. A future mmap optimization must
preserve integrity and safe lifetimes; these results do not justify skipping
verification for mutable/untrusted files.

## Memory and cache conditions

Each process starts a fresh 420 MiB user cache. Same budget does not mean same
resident expert count: F32 holds 17 experts/408 MiB, BF16 35 experts/420 MiB.
Prompt-0 profiled accesses: 1,024 each. Faer hits/misses/evictions:
188/836/819; Auto: 211/813/778. Benefits combine representation/import/kernel
changes and cache behavior, not pure kernel speed alone.

Observed whole-process peak RSS: faer 2,323,104–2,323,592 KiB; Auto
2,335,608–2,336,096 KiB. Dense weights and a filled cache dominate residency.
Per-expert resident payload halves; on-disk BF16 files are unchanged.
**Process RAM does not halve** under equal nearly
filled byte budgets. OS file cache is separate and not fully accounted here.

## Reproduction and evidence

Frozen campaign program
requires the existing owned cloud bootstrap and a validated `job.json` containing
the binary digest and dedicated staging bucket. Package it with the static
`cloud-generate` binary, `prepare.py`, `jobs.py`, `reference.py`, `sources.json`
and `compare_auto_generation.py` in the cloud runtime directory. It provisions
nothing. Download only pinned, SHA-verified manifest sources on cloud. The
helper's Python packages are oracle/lab dependencies, not Rust runtime needs.
The native driver and offline admission commands are in
[PERF-084](real-auto-preflight.md). Cloud timeout must be at most 1,200 seconds;
the job uses an earlier internal deadline. The operator must collect evidence
on failure and delete the dedicated stack/temporary role after completion.

[Reduced results/provenance](real-auto-generation-results.json) retain all 21
sample timings, cache/RSS metrics, IDs, full-vector float32 digests, original
output digests, profiler data, source/binary/payload hashes and phase timestamps.
[Independent verification records](real-auto-generation-independent.json)
preserve all comparison errors and gold reuse. Complete raw logit JSONs remain
in ignored local evidence to avoid large repository blobs. No account, resource name,
external IP, host identity or personal path is published.

Executed preparation: 14 Linux driver tests, static release build, binary
capability check, 85 offline infrastructure tests and 3 controller rehearsals.
Earlier Windows workspace checks are in PERF-084. Hosted CI is not launched.

## Costs, failed attempt and cleanup

The first attempt downloaded 14,238,933,887 bytes successfully, then the
controller rejected a 1,500-second job timeout above its 1,200-second bound.
No model execution occurred. A secondary missing-report error is retained in
private logs. Its stack, instances, volumes and temporary role were removed
before correction. The timeout and missing-report handling were corrected;
local rehearsal checks passed before the separate successful attempt. No
further paid retries were started.

Successful attempt: cloud receive/reference-package setup 89.010 s; verified
conversion 97.805 s; job wall 859.223 s including nested preparation, all native
samples and independent verification. These are nested clocks, not additive
totals. Operator phase timestamps retain infrastructure/startup/teardown costs.
Successful teardown took approximately 291 s; cleanup verified at
2026-10-29 15:24:04 UTC, including zero owned instances/volumes and deleted role.

The prospective cumulative estimate **including the failed attempt and this
campaign** was EUR 14.55, with tax/FX stress, ancillary and cleanup allowances;
no credits were subtracted from the EUR 15 gate. This is not a bill. The final
read-only billing query showed USD 3.7252674497 posted usage offset by
USD -3.7252674496 credits, still estimated; today's new campaign usage was not
yet confirmed posted. No claim about final charges or exact credit balance.
