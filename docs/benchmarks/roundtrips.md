# Fewer RPCs: direct metadata reuse and same-provider expert grouping

Executed 2026-10-23. [Raw attempts](routed-roundtrips-results.json),
[main summary](roundtrips-summary.json),
[collection follow-up](roundtrips-grace-validation.json),
[independent cleanup](roundtrips-cleanup.json).
[ADR0018](../adr/0018-bounded-metadata-and-expert-batches.md) documents protocol,
expiry, opt-in and resource limits. Code was an uncommitted implementation on
`feat/bounded-expert-batches` based on `af6f2f49032555481570d1c2573ef064d71c4fe0`;
exact executable and matching manifest hashes are retained. Rust1.98.1 release.

## Reproduce and validate

```powershell
./benchmarks/remote-server.ps1 -Credential $credential -ComputerName windows-peer-b -ServerAddress 203.0.113.20 -ClientAddress 198.51.100.10 -Sized -TransportComparison -RoundTripComparison -Trials 3 -Iterations 20
./benchmarks/summarize-roundtrips.ps1 -AttemptIndex 0
# Separate short validation of corrected provider collection:
./benchmarks/remote-server.ps1 -Credential $credential -ComputerName windows-peer-b -ServerAddress 203.0.113.20 -ClientAddress 198.51.100.10 -Sized -TransportComparison -RoundTripComparison -Trials 1 -Iterations 3
./benchmarks/summarize-roundtrips.ps1 -AttemptIndex 1 -RequireProviderSummary
```

Use in-memory credentials. The [existing harness](../../benchmarks/remote-server.ps1)
creates scoped TCP/UDP rules and temporary independent identities, validates
copied executable/manifests, and removes owned application artifacts. It keeps
the separately authorized WinRM access setup. The [validator](../../benchmarks/summarize-roundtrips.ps1)
checks all outputs, workload/identity, RPC counts, preparation count and available
cache summaries. Missing provider summaries remain explicit, not fabricated zeros.

## Workload and boundaries

Requester Windows build26300, i7-1355U,34,029,125,632 bytes RAM. Provider Windows
Windows build20348, virtual Windows environment, Xeon Silver4310,8,588,910,592 bytes RAM,
1,312,664KiB free before the main preparation. Provider one affinity bit and
BelowNormal priority; requester harness defaults. Same Windows test network,
not two physical LAN PCs. OS page cache, physical storage, contention/power
state are uncontrolled. QUIC owns two runtime workers; TCP adapter is synchronous.

Synthetic reference f32,16 experts/top2/seed42; input/hidden32/128,256/1024,
1024/4096. Both hosts retain full stores for the explicitly local numerical
oracle. Decoded cache budgets1/5/65MiB hold two experts. This is not a capacity
experiment, real model, batched GEMM, CPU fusion or concurrent expert dispatch.

Three paired trials per shape/transport use TCP/QUIC, QUIC/TCP, TCP/QUIC order.
Each process runs20 iterations. Each iteration measures one Ping, one local
oracle, and all three candidates, rotating candidate order by iteration:

| Candidate | Steady inference RPCs | Behavior |
| --- | ---: | --- |
| Baseline | 3 | Fresh Describe, two sequential Execute requests |
| Cached metadata | 2 | Revalidated bounded metadata, two Execute requests |
| Cached + grouped | 1 | Revalidated metadata, one input and both experts in ExecuteBatch |

The server executes the same two FFNs sequentially; grouping preserves the
requester's original weighted accumulation order. Both upgraded endpoints opt
in; the serving process requires `--expert-batches`. Single-expert routing,
DHT, adaptive scheduling and production defaults are unchanged.

All candidate outputs are independently compared with the local oracle:
**1080/1080 match exactly** (360 iterations across18 process trials,3 candidates).
Every run: one authenticated connection,141 requests/140 reused/no failures:
20 Ping +60 baseline RPCs +40 cached RPCs +20 grouped RPCs +1 metadata preparation.
Preparation is a direct authenticated Describe observation lasting <=30s, not
a signed DHT lease. No run refreshes it. Server model/subset checks remain active
per Execute/ExecuteBatch; failures are never automatically replayed.

## Main timings

Means below pool57 repetitions per group after excluding each process's first
observation. Every first row is retained; OS pages are not guaranteed cold.
Timings include routing/validation, remote request/reply and aggregation; they
exclude initial TLS/QUIC setup (in first Ping), metadata preparation (separate),
local oracle, JSON output and WinRM control/cleanup. No nested timers are added.

| Input/hidden | Transport | Baseline mean | Cached mean | Grouped mean | Baseline/grouped |
| --- | --- | ---: | ---: | ---: | ---: |
| 32/128 | TCP/TLS | 179.0061ms | 119.1999ms | 59.5148ms | 3.008x |
| 32/128 | QUIC | 183.2696ms | 117.5847ms | 57.3775ms | 3.194x |
| 256/1024 | TCP/TLS | 175.9913ms | 123.3753ms | 62.6680ms | 2.808x |
| 256/1024 | QUIC | 189.0134ms | 131.8134ms | 69.4408ms | 2.722x |
| 1024/4096 | TCP/TLS | 214.2151ms | 160.4156ms | 97.9312ms | 2.187x |
| 1024/4096 | QUIC | 209.9500ms | 148.6652ms | 89.1767ms | 2.354x |

Medium TCP baseline/cached/grouped medians:158.9058/105.7686/54.1497ms;
p95:242.4830/230.4243/108.6051ms. Corresponding QUIC medians:
158.1767/106.6039/54.8142ms; p95:333.8127/287.4261/147.1033ms.
Percentiles use nearest rank; correlated samples in three ordered trials are
not confidence intervals. Per-run baseline/grouped mean ratios range2.0401..3.2685
over18 runs. These are observed improvements for this workload/route, not a
general real-model or transport-wide guarantee.

Metadata preparation is not free. Mean one-time preparation per process:
TCP55.7808/58.4942/52.2429ms; QUIC67.7193/59.4015/48.8847ms for the three shapes.
For medium TCP, spreading58.4942ms over20 calls adds2.9247ms per call: the warm
grouped mean plus that amortized preparation is65.5927ms. This is a normalized
steady-cost calculation, not separately measured command wall or a startup
measurement. A fresh first inference must pay preparation and connection setup;
cached metadata alone does not remove its first Describe. Expiry/restart/churn
can require more preparation and reduce amortization.

Fewer request/reply exchanges and transmitting the input once per group improve
this implementation. Packet routing, wire-only delay, serialization CPU and
provider queue/compute costs were not separately attributed. These figures do
not establish that QUIC is universally better, or that complete language-model
tokens would obtain the same speedup.

## Telemetry limitation and bounded collection follow-up

The first strict summary check [reported incomplete telemetry](roundtrips-validation-initial.json).
Two small QUIC runs have complete successful requester samples but only READY in
provider stdout: the harness took metrics on the still-running provider and
immediately killed it before `serve-summary`. Preserve those raw rows. Provider
cache counters are available for16/18 runs, each2 loads/118 hits/no errors or
evictions; the other two are unavailable. All18 requester caches have2 loads
and no errors/evictions. No numerical/transport inference failed.

Collection now waits up to6000ms for the owned provider after the measured
requester command, then explicitly records any forced stop. This is a harness
change, not a runtime timeout increase. A short follow-up across all three
shapes/transports verifies another**54 outputs**,6/6 provider summaries,2 loads/
16 hits/no errors/evictions and22 requests/21 reused per run; no forced stop.
All six providers had already exited at snapshot, so the nonzero waiting branch
and the original rare interleaving were not reproduced. Do not claim measured
graceful-wait latency or complete coverage of that race. The extra6s is a bound,
not a sampled shutdown delay. The follow-up is not pooled into main performance
results (only2 warm observations/group).

Main harness wall264,525.6335ms; follow-up66,222.0244ms, including all nested
preparation, transfer, measurement and cleanup. Main cleanup removes578,904,326
server bytes; follow-up578,718,144; each removes571,372,250 local weight bytes.
Independent final verification confirms both owned roots/rules absent, no test
TCP/UDP endpoints or Mesh processes, and retained WinRM/audit. Cache payload
budgets are not process RSS caps; provider process snapshots are opportunistic.

## Validation and next experiment

Fmt check, workspace build, workspace tests (**220 passed**), Clippy with warnings
denied and release build all executed. New tests cover frame/count/output bounds,
truncation, duplicates/nonfinite values, expired/owner/domain/model mismatch,
stale provider subset, missing weights, no replay, full-batch prevalidation,
one-expert cache, mixed placement with32 varying inputs, and real TCP/QUIC
processes. Grouping is disabled by default. Kernels/I/O are not preempted, and
frame limits do not become per-expert CPU quotas when opting into grouped work.

Next: per-call workspace reuse and measured fusion/allocations on identical
numerical workloads, then reduced-copy framing, mmap-compatible immutable
storage and Candle CPU evaluation. Keep each independent of this measured
network change; small real-MoE integration and physical LAN remain separate work.
