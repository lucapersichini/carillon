# Complementary stores and varying routes, PC to server VM

Executed 2026-10-23 using [the harness](../../benchmarks/partial-capacity.ps1).
[Raw evidence](partial-capacity-results.json) retains outputs, model/routes,
inventories, process results, cache counters, executable hashes and cleanup.
Run `./benchmarks/summarize-partial-capacity.ps1` to independently validate and
derive the figures below. Source was an uncommitted implementation on
`feat/partial-capacity-traces` based on `912bbc86bac43b72d3c8aa65858535b8171ee76b`;
exact release binary SHA256 values are in the report. Stable Rust1.98.1.

This is a **declared storage-budget / placement dependency** experiment. It is
not a physical memory breakthrough: the full model also runs locally through
SSD with the same bounded decoded-payload cache. Synthetic f32 FFNs are not
language-model tokens or complete Transformer decoding.

## Setup and reproducible sequence

16 experts, top2, input256, hidden1024, seed42, reference backend. Requester:
Windows11 build26300, i7-1355U, 34,029,125,632 bytes system RAM. Provider:
Windows virtualized VM, Xeon Silver4310, 8,588,910,592 bytes RAM,
1,353,480 KiB free before preparation. Both commands use one affinity bit and
BelowNormal priority. Windows test network Windows test network path, not two physical
LAN PCs. Physical server storage type and current background load are unmeasured;
requester storage inventory is in [the environment report](environment.json).

1. Full store creation with a 20MiB file budget fails before creating a directory.
2. An explicitly unrestricted 64MiB preparation creates a full store. Its
   SSD-backed oracle runs trace indices0..127 with a 3MiB payload cache.
3. The oracle process terminates and its full store is deleted.
4. Each host independently prepares only even/odd experts under 20MiB. Both
   retain identical full manifests/hashes; eight payload files per host, disjoint
   filenames. No full payload copy remains as an inference participant.
5. Persistent TCP/mTLS runs the same trace, checks all outputs/routes/model IDs,
   then tests unavailable provider and explicit restart with the retained identity.
6. Remove application files, identities, processes and temporary test firewall
   rule. Keep the separately authorized WinRM access configuration.

Use an in-memory `PSCredential`, never put credentials in scripts/results:

```powershell
./benchmarks/partial-capacity.ps1 -Credential $credential -ComputerName windows-peer-b -ServerAddress 203.0.113.20 -ClientAddress 198.51.100.10
./benchmarks/summarize-partial-capacity.ps1
```

For individual preparation/trace commands:

```sh
mesh-cli prepare-cache --cache-dir even --experts 16 --top-k 2 --input-size 256 --hidden-size 1024 --seed 42 --disk-budget-mib 20 --owned-parity even
mesh-cli prepare-cache --cache-dir odd --experts 16 --top-k 2 --input-size 256 --hidden-size 1024 --seed 42 --disk-budget-mib 20 --owned-parity odd
mesh-peer run-trace ADDRESS --cache-dir even --cache-budget-mib 3 --iterations 128 --persistent --tls-cert CLIENT.der --tls-key KEY.der --trust-cert SERVER.der
```

The provider must serve `odd` with matching TLS/persistent flags. Preparation
transiently generates all experts one at a time to compute the complete content
identity; it persists only the selected half. No runtime synthesis/fallback exists.

## Results

**128/128 outputs exactly match**, all16 experts activated. Of256 expert calls,
130 execute locally and126 remotely. Each store contains **16,818,958 bytes**,
including638-byte manifest; full storage would be **33,637,278 bytes**. Thus each
half satisfies the20MiB creation budget and a full store does not. A budget is
an application creation guard, not an OS-enforced quota or proof of hardware need.

| Per synthetic step | Full local SSD oracle | Distributed partial stores |
| --- | ---: | ---: |
| Mean, all128 samples | 12.66973ms | 131.98330ms |
| p50 / p95, nearest rank | 12.449 / 16.5944ms | 122.8242 / 244.7617ms |
| First observation | 13.4288ms | 206.2357ms |
| Mean of remaining127 | 12.66376ms | 131.39864ms |

These phases run sequentially, not alternated randomized trials; do not infer a
transport-only difference or compare directly with the fixed-route size sweep.
`elapsed_us` includes activation generation, explicit route reporting and normal
inference (which routes again); distributed inference also includes Describe and
sequential Execute RPCs. Startup, preparation, JSON formatting/printing and
WinRM control/cleanup are outside that timer. First observations are retained;
later observations are not guaranteed warm, because routing changes and eviction
continues. OS page cache is uncontrolled: bytes_read are application reads, not
measured physical SSD traffic. Overall harness wall **64,089.5785ms** contains
all nested phases and is not additive to per-step latency.

| Cache counters after trace | Full local oracle | Requester even | Provider odd |
| --- | ---: | ---: | ---: |
| Loads / hits / evictions | 249 / 7 / 248 | 117 / 13 / 116 | 113 / 13 / 112 |
| Application bytes read | 523,470,210 | 245,967,930 | 237,558,770 |
| Peak decoded payload bytes | 2,102,272 | 2,102,272 | 2,102,272 |
| Load errors | 0 | 0 | 0 |

Each 3MiB cache holds one expert; no second expert fits simultaneously. Requester
sampled peak working set was15,523,840 bytes, so payload budget is plainly not an
RSS cap. Provider RSS was **not captured** because it exited before the final
process snapshot; its final cache summary is retained. Sampling every20ms can
miss short peaks and is not an enforced process memory ceiling.

One authenticated TCP connection,254 requests (128 Describe +126 Execute),
253 reused, zero session failures. After provider exit the next required
inference fails with `connection timed out`, no output, in **5097.3359ms** command
wall. After explicit restart, one correct inference completes in **368.2806ms**
command wall. These are bounded offline/recovery checks, not automatic discovery,
crash detection, mid-request replay, failover or recovery throughput measurements.

Remote cleanup removes24,149,590 bytes, the test directory and firewall rule;
local stores/private identities are removed. An [independent cleanup check](partial-capacity-cleanup.json) confirms zero test listeners/processes and no owned directory/rule. WinRM remains intentionally enabled.

## Validation and remaining work

`cargo fmt --all -- --check`, `cargo build --workspace`, `cargo test --workspace`
and `cargo clippy --workspace --all-targets -- -D warnings` executed successfully
(offline dependencies, stable override matching1.98.1); **212 tests passed**.
An initial restricted-sandbox test invocation could not use required sockets and
was interrupted; the complete suite was rerun with networking permitted. This
was an environment restriction, not an accepted runtime failure. No timing
measurement of that unsuccessful invocation was retained.

New process tests also compare32 varying outputs per transport on loopback TCP
mTLS and QUIC, and reject a manifest-only requester missing a required local
expert. This does not benchmark QUIC on the test network route.

Next: small licensed real-MoE expert/router integration and numerical oracle,
actual process memory/admission limits, physical two-PC LAN measurement,
more than one remote provider, then staged4/8/20-PC experiments. Current results
demonstrate complementary resource use while retaining the unfavorable feasible
local-SSD comparison. No large model capacity or latency speedup is claimed.
