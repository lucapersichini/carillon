# Full-checkpoint CPU comparison and recovery confirmation

Executed 2026-10-28, source `1307bb21aae49ad51f5643a015c0dfa4569c943e`,
static artifact workflow `40698216460`, Rust 1.98.1, faer 0.24.4 and
matrixmultiply 0.3.10 (locked dependencies). This one bounded campaign
passed its numerical, fault and recovery gates and verified cloud teardown.
[Machine-readable evidence](cloud-cpu-baseline-results.json) retains every
sample, cache counter, route fingerprint, raw-file fingerprint, oracle comparison
and phase duration. PERF-072 in the [single index](performance-index.md) tracks
this experiment; earlier incomplete campaigns remain in [the historical report](cloud-full-checkpoint.md).

## Method and boundaries

Use the same pinned `allenai/OLMoE-1B-7B-0924` checkpoint and conversion as the
[full-checkpoint method](cloud-full-checkpoint.md), with all 16 layers and 1,024
experts. Original BF16 tensors feed F32 numerical paths. Only backend policy
changes. This base completion model is not an instruction/chat checkpoint.
Backend selection uses native reference, matrixmultiply (`matrix`) or faer, for both dense
projections and experts. This compares implementations of the same model;
matrixmultiply and faer are CPU dependencies, not different models or NVIDIA
GPU inference. Default arithmetic remains reference.

Three Linux 4 vCPU / 32 GiB (Intel Xeon Platinum 8375C) nodes: four vCPUs, approximately 30.82 GiB usable RAM each,
64 GiB gp3 block storage each, private same-AZ private network and cluster placement. Reported CPUs:
Intel Xeon Platinum 8375C @ 2.90 GHz; Linux.12.20261026,
kernel 6.18.56-125.164.amzn2023.x86_64. block storage is network-backed storage, not local
physical NVMe. Hardware probes completed before timed generation.

The 15 CPU comparisons run **locally on one cloud node**, with one numerical
thread and the same 420 MiB decoded expert-cache allowance. Each native request
starts a fresh catalog/process. The OS page cache is uncontrolled. The first
prompt, `The capital of France is`, runs three rounds with backend order
reference/matrix/faer, matrix/faer/reference, faer/reference/matrix. Then
`Rust is a programming language` runs matrix/faer/reference and
`Once upon a time` runs faer/reference/matrix, once per backend. All requests
generate four tokens. Identical prompt runs must retain identical complete
layer/expert traces, token IDs, precision, thread and cache policy. Trace
collection overhead is included uniformly in native time.

The JSON reports native generation wall time, separately timed dense
initialization and per-prediction time. Native wall excludes initialization,
process launch, remote-command service/control-plane and checkpoint preparation. First prediction
includes prompt processing and is **not** streaming client-observed TTFT: the
example emits final JSON. Subsequent decode rate is three tokens divided by
the sum of prediction times for steps 1–3. This tiny sample is not a sustained
throughput, concurrency or p99 measurement.

## Observed CPU results

First prompt, three observations per backend:

| Backend | Median native four-token time | Range | Median subsequent decode |
| --- | ---: | ---: | ---: |
| Reference | 36.748 s | 36.740–36.777 s | 0.185 token/s |
| matrixmultiply | 31.699 s | 31.438–31.920 s | 0.207 token/s |
| faer | 28.815 s | 28.673–29.020 s | 0.228 token/s |

Faer reduces median whole-request time by 21.6% versus reference (1.275×
throughput ratio for this fixed request), and 9.1% versus matrixmultiply.
Subsequent decode improves about 23.5% versus reference. These are observed
differences for this constrained profile, not the larger synthetic-kernel gain.

Other prompts have only one observation per backend:

| Prompt | Reference | matrixmultiply | faer |
| --- | ---: | ---: | ---: |
| Rust… | 40.151 s | 34.430 s | 31.081 s |
| Once… | 33.167 s | 29.086 s | 26.024 s |

Each first-prompt request records 836 misses, 819 evictions and 188 hits.
The other two prompts record 896/879/256 and 751/734/145 respectively, identical
across backend policies. Resident expert payload peaks at 427,819,008 bytes
(408 MiB, 17 decoded experts); process peak RSS spans approximately
2,267–2,269 MiB. Payload bounds do not bound total RSS or OS file cache.
Frequent reloads, integrity checks and conversion remain work in this profile;
their separate timing contribution was **unmeasured in this cohort**. A later
[partial phase campaign](cloud-expert-profile.md) measures them separately,
with its incomplete gates explicitly recorded. Counters alone do not prove
storage is the dominant bottleneck. The 32 GiB VM is deliberately running with
a small decoded cache: this is not a fully resident, best four-core baseline,
nor proof the model exceeds one machine's capacity.

## Numerical, failure and recovery gates

All 15 CPU samples and the separate one-token distributed recovery pass the
independent handwritten PyTorch 2.5.1+cpu oracle, using original pinned shards,
F32 full-prefix recomputation and four oracle threads. All 61 predictions match
greedy IDs; 3,068,544 logits pass unchanged tolerance
`abs_error <= 1e-4 + 2e-4 * abs(reference)`. Maximum absolute error is
`4.00543212890625e-5`. Four unique gold records contain 13 unique predictions;
their results are reused across the 61 direct comparisons. This is not 61
independent gold executions or the official Transformers implementation.
Oracle timing uses different batching/prefix/cache/thread conditions and is not
a comparable native performance baseline.

Four explicit fault checks pass: persistent TLS disconnected peer returns
`connection_refused`; persistent TLS silent peer, disconnected QUIC peer and
silent QUIC peer return structured `timed_out`. Each failure is expected and
bounded, rather than a successful inference. Afterward the reference-policy
parallel QUIC recovery succeeds, with 155 and 163 expert calls to the two remote
workers, plus local expert execution. Its one predicted token also passes the
independent oracle. This confirms the previously missing cloud robustness gate;
it does not repeat the earlier TLS/QUIC transport speed comparison. Optimized
backends are currently selectable only for local cloud generation: no optimized
distributed-worker speedup is established here.

## Setup, execution and cleanup costs

These are non-overlapping controller phase intervals, not kernel timings:

| Phase | Wall seconds |
| --- | ---: |
| Provisioning and readiness wait | 390.168 |
| Artifact staging and capability verification | 150.622 |
| Cloud source downloads | 154.815 |
| Conversion and offline oracle installation | 236.360 |
| Checkpoint-ready to frozen sample plan | 101.584 |
| CPU samples, faults and recovery | 830.235 |
| Independent oracle and validation | 39.497 |
| Evidence collection before deletion | 70.231 |
| Stack deletion and verification | 228.219 |

Eighteen verified cloud downloads total 14,045,924,208 bytes. Conversion reports
97.669 s and 13,845,285,163 output bytes; this time is nested within the
236.360 s combined preparation interval and must not be added again. Model
weights never pass through or execute on the operator workstation. Runtime
archive staging, supervision and result collection do use the workstation.

Supervisor exits 0 after stack DELETE_COMPLETE, zero active owned instances,
zero owned volumes and deletion of the temporary execution role. Local power
guard is released. No extra campaign or paid retry was started.

The cumulative prospective reserve was USD 8.34 historical plus USD 4.21 for
this campaign, USD 12.55 total / EUR 14.50 under stressed conversion/tax margins.
This is a budget estimate, not a charge. Before launch, estimated the provider's cost report
usage through October 27 was USD 2.7292406121 offset by credits of
USD −2.7292406125; this does not establish final billing or coverage of this
new campaign. Credits were not deducted from the EUR 15 spending ceiling.

## Engineering decision

Retain the opt-in faer path: its benefit now survives complete real-checkpoint
generation under this matched one-thread/cache profile. Keep reference defaults
and the matrix comparison/fallback. R1's cloud fault/recovery confirmation is
complete for these explicit cases; R2 remains partial. Next instrument expert
loading/hash/conversion and compute separately, test cache residency/persistence,
then compare matched multi-core execution before selecting distributed worker
policies or scaling to more peers. None of these results establishes 10–20
token/s, multi-user service, 20-node scaling or business deployment readiness.
