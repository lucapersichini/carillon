# LAN experiment: 2 to 20 ordinary PCs

The intended first physical deployment is the user's LAN, eventually
about twenty PCs contributing approximately 20 GB RAM each. This is a future
experiment, not an executed benchmark or a supported twenty-node model release.
Use measured hardware/network characteristics rather than assuming identical
machines or a particular Ethernet speed.

The [two-PC procedure and evidence wrapper](../benchmarks/lan-peer.md) now use
the implemented `bench-peer` command. Loopback smoke verification is recorded
separately from the physical deployment still to be executed.

## Capacity and latency hypotheses

Capacity beyond one node is the primary objective; latency improvement over an
already feasible local workload is secondary. Follow the explicit
[capacity-first experiment](capacity-first-validation.md): partial expert sets,
declared resource limits, varying routes, no hidden full-model fallback, and a
local-SSD baseline where feasible. Current test network full-store comparisons are
overhead evidence, not proof of increased model capacity.

Twenty contributions of 20 GB give 400 GB nominal aggregate RAM when the same
units are used. This is distributed capacity, not a single shared address space.
Usable expert capacity must deduct router/non-expert components, attention/KV
cache, temporary buffers, runtime/OS reserve and deliberate replication. Expert
placement must respect per-node capacity, and a single expert/backend workspace
must fit an eligible execution node. Current payload accounting does not impose
a hard cap on total process RSS.

A LAN is expected to have less variable communication delay than residential
Internet, but this must be measured. Current loopback measurements have no
physical Ethernet path; LAN is not expected to improve that transport baseline
automatically. More peers can increase available capacity and independent-request
throughput while increasing one token's critical-path latency. Existing peer
inference executes selected experts sequentially against one selected remote
provider; it does not yet parallelize experts across twenty machines.

## Deployment gates

1. Start with the existing explicitly paired mutual-TLS `serve`/request path on
   two machines and a synthetic workload. Authenticate both directions using
   exchanged public certificates; keep private keys on their originating host.
   Verify numerical output and bounded failure behavior before measuring speed.
2. The unified `node` and its DHT currently enforce loopback endpoints and dials.
   Do not remove that policy globally to run a LAN experiment. A subsequent
   implementation needs an explicit opt-in LAN scope, bounded address policy and
   authenticated inference, with tests that preserve default loopback behavior.
   Discovery signatures do not enroll a TLS identity or verify contribution.
3. Verify process RSS and available RAM under load, in addition to the existing
   decoded-weight payload cache budget. Set contribution limits with headroom
   for the user's ordinary work. No hard 20-GB process limit is implemented yet.
4. A real model requires verified actual weights/routing and the remaining
   Transformer operations, attention, KV cache and decoding. Synthetic expert
   capacity does not demonstrate complete large-model inference.

## Staged measurements

| Stage | Main question | Comparisons |
| --- | --- | --- |
| 1 PC | What is the local floor? | Identical weights, backend, precision, cache budget and input trace; application-cold and warm separately. |
| 2 PCs | Can one remote expert provider execute correctly? | Local vs authenticated remote; setup, metadata, execution and command wall time; disconnect and restart. |
| 4 PCs | Does placement help? | Static placement vs measured cost model when implemented; fast/slow CPUs and a saturated provider. |
| 8 PCs | What limits capacity and throughput? | Distinct versus replicated experts; several independent sessions; switch/uplink utilization and memory pressure. |
| 20 PCs | Does useful scaling persist? | Same workloads and offered resources; tail latency, throughput, availability and recovery under controlled departures. |

Collect CPU model/core limits, RAM available/contributed, storage type, OS/Rust and
backend version, quantization, dimensions and actual topology/link configuration.
Record application RTT, sustained tensor transfer rate, queueing, cache loads and
hits, execution time, RSS, bytes transferred and per-request p50/p95/p99 with sample
counts. For real models, add time to first token and time per decoded token.
Distinguish a single conversation's latency from concurrent-session throughput.

The capacity experiment should include a workload fitting one PC and one that
requires distributed storage; report each separately. Keep successful and failed
trials and link them in `docs/benchmarks/performance-index.md`. No 20-node speedup,
400-GB usable weight budget or specific model capacity is promised in advance.
