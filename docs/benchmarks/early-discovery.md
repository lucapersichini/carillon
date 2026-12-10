# Incremental discovery and authenticated early selection

This experiment compares full discovery with early selection using five fresh
requester processes per mode in each of two cases:
both providers live, and preferred provider B stopped while its signed lease is
still valid. Run from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File benchmarks/early-discovery.ps1 -Iterations 5
```

Both modes use the same loopback bootstrap A, unified providers B/C, manifest-only
requester E, explicit TLS trust order B then C, and deterministic reference-f32
synthetic model (16 experts, top-k 2, input 8, hidden 16, seed 42). Both provider
caches are warmed before measurements. Each sample starts a fresh requester with
one inference, a new DHT lookup, and health caching disabled. Matched pairs
alternate full/early order. The script verifies every output against local
reference within absolute error 1e-6 and requires two remote expert executions.

Full discovery gathers bounded claims before metadata selection. Early discovery
continues driving DHT while a single worker probes authenticated metadata, and
may stop once a trusted compatible provider is prepared. No activations are sent
during probes. Early selection uses preference among bindings already known;
it may choose C before B's claim arrives even when B is live. The script records
the actual chosen provider, probe counts, partial coverage and phase metrics;
it does not require B to be discovered or probed first. Once B is stopped, all
successful results must come from C. Execution failure never triggers replay to
another replica.

The common comparison is `request_us`, spanning DHT setup through numerical
output readiness. It excludes initial identity loading, TLS configuration,
runtime construction, and local Peer initialization. `cli_wall_us` independently
measures the complete requester process, including that setup and teardown.
Use these common metrics to compare modes. Early `lookup_us` includes metadata
selection, with subsequent `inference_us` covering execution only; full lookup
precedes metadata selection plus execution. Those phase timers are not equivalent
between modes. Nested timers overlap and must not be added to obtain latency.

The generated `early-discovery-loopback.json` includes all sample outputs, raw
JSONL paths under ignored `target/`, numerical errors, source HEAD/dirty status,
binary and lockfile hashes, CPU/RAM/storage, OS/Rust, model dimensions, TLS/DHT
topology, lease TTL, selected providers and actual coverage. RSS and traffic bytes
remain explicitly unmeasured. Five samples and uncontrolled OS scheduling/page
cache support an exploratory comparison only; no LAN, scaling, real model or
general throughput benefit is established by this synthetic loopback experiment.

## Executed results

Measured 2026-10-22 22:56 UTC (2026-10-23 Europe/Rome), Intel i7-1355U,
34,029,125,632 bytes RAM, Windows 10.0.26300, Rust 1.98.1 release. Raw data:
[early-discovery-loopback.json](early-discovery-loopback.json).

| Five samples per cell | Full | Early |
|---|---:|---:|
| Both live: common request median | 88.3876 ms | 92.1161 ms |
| Both live: request min–max | 67.6277–117.7388 ms | 78.5187–107.8040 ms |
| Both live: full CLI wall median | 149.8205 ms | 166.6627 ms |
| B stopped: common request median | 4105.7202 ms | 2107.3857 ms |
| B stopped: request min–max | 4092.3195–4174.2149 ms | 2094.5155–2123.3407 ms |
| B stopped: full CLI wall median | 4156.7969 ms | 2155.1408 ms |

All twenty outputs match the local reference exactly (maximum absolute error
zero), with two remote experts per inference. All ten live calls chose B; all
ten outage calls chose C. Each live call used one successful Describe. Each
outage call used two Describes, one failure, in both modes. Every sample observed
two provider identities. Early cancelled discovery before a terminal event in
two of its five outage calls; the other three queries completed while metadata
preparation was still in progress. One cancelled snapshot retained one pending
request. Those are pre-cleanup query counters, not evidence of a leaked worker;
explicit finish and runtime teardown release the requester state.

The measured outage benefit comes mainly from overlapping the two-second DHT
query tail and the two-second dead-endpoint probe, rather than removing either
cost. This reduces their combined critical path in this experiment. With live
providers, early's median is slightly worse; five samples cannot establish the
size or cause of that difference. Ten-millisecond driving slices, blocking-worker
dispatch and preparation add possible overhead, but no profile isolates their
contributions. Keep full search as default. Do not extrapolate these figures to
LAN/Internet, real models, general speedups, or a combination with retained health
history; that combination has not been benchmarked here.

Validation: the final workspace suite has **156** passing unit/integration tests,
with formatting, build and warnings-denied Clippy checked on Windows. Coverage
includes bounded incremental queues across unrelated events, terminal-error
retention, explicit query cleanup, metadata-only TLS preparation, prepared Execute
failure with an untouched healthy alternate, trust/expiry revalidation and draining
a stalled metadata worker after pipeline deadline. Process tests cover early
outage failover, all providers stopped, and an untrusted provider receiving no
inference connection. Linux CI is checked through the PR.

A read-only independent review found no blocking implementation issue after the
additional safety tests. It identified a remaining integration-coverage limit:
at that milestone the end-to-end orchestration had not been driven with a deliberately delayed
second healthy provider arriving while the first Describe is stalled. Queue
retention, worker draining and no-execution-before-preparation are tested
separately; this report does not claim the combined controlled interleaving.
Broader delayed/adversarial hint coverage and false-failure measurements are
required before changing the default policy.

An initial Clippy run rejected the placement of the test module; it was moved.
A subsequent targeted deadline test exposed an accepted socket still operating
nonblocking on Windows; the fixture now explicitly sets blocking mode before its
controlled stall. The corrected targeted test and complete suite passed. These
development failures are retained in DEV-003 of the performance index; neither
is presented as runtime inference overhead or an optimization result.

Follow-up: the [controlled real-network validation](controlled-discovery.md) now
covers the specific delayed healthy provider arriving during a blocked Describe,
plus deadline expiry with that hint already present. Five repeated test processes
passed both cases. This closes that integration gap; it does not change the
release benchmark numbers, broaden them to arbitrary churn or change the default.