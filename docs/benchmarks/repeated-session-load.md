# Repeated three-user shared-session laboratory

This opt-in Windows/PowerShell7 experiment runs the existing full16-layer OLMoE
selected-weight trace repeatedly. Each context predicts806then2181 from prompt510;
K/V is reset by Cancel/Open between rounds. This is repeated real inference,
not extended-context decoding, arbitrary chat or a multi-hour soak.

```powershell
cargo build -p mesh-peer --example session-service --example full-model-peer --features model-generation --release --locked
cargo build -p mesh-peer --bin mesh-peer --release --locked
./benchmarks/session-load.ps1 -Source VERIFIED_GENERATION_FIXTURE -Catalog VERIFIED_FLAT_CATALOG -ExpertTransport tls -Rounds 3 -Output .local-lab/load-tls
```

Requires existing verified PERF-048 bundles/flat catalog and release binaries;
no download, Python production dependency, GPU or VM setup. -Rounds permits1..3,
default3. -ExpertTransport is tls(default),persistent or quic; grouped local/remote
execution is always enabled in this harness. Disable by not running it. Normal
CLI and regular serve profile retain their existing defaults. Output must be a
new directory inside ignored .local-lab. Fresh private identities/markers and all
stdout/stderr/sample CSV are retained; cleanup stops only its own hidden children.
No driver/firewall/cloud/host-network/shared-machine changes.

Raw server syntax is the existing session-service serve syntax with serve-load
instead, followed by the same optional remote configuration and parallel marker.
It admits3contexts under2MiB persistent K/V,4I/O workers,3queued tasks,256accepted
connections and600second service lifetime. I/O2s, reply45s, idle5s are unchanged.
The default serve remains2contexts/1MiB/2queued/64accepted/180s. Full-model-peer
serve-load has the same7arguments as serve but permits4096one-shot TLS sockets
or16persistent/QUIC connections, each still bounded by existing request/age/I/O
limits. This is bounded successive connection admission, not parallel worker
execution or a new public service. Both adapters remain loopback-only.

The new client syntax is
`session-service load IDENTITY TRUST ADDRESS START_MARKER ROUNDS DELAY_MS SEQUENCE_BASE`.
Rounds1..3, delay0..1500ms and base1..10000 are checked. Three harness clients use
nonoverlapping sequence ranges; the third delays1500ms before each Next. Each
round verifies two native predictions, replay/stale-position rejection, final
status, Cancel and NotOpen. No uncertain request is automatically retried.
The client prints readiness after first Open; the harness releases a shared start
marker only after all three are admitted. Repeated wrong positions never advance K/V.

After the main load, `abandon-load` opens sequence9001 then exits without Cancel.
A healthy client completes a new trajectory while that abandoned context expires;
`probe-load` uses9002 to require NotOpen. Only add waiting if fewer than6seconds
have elapsed since abandonment. Then stop the owned worker if still running and
require the existing fault client to receive Fault and then NotOpen. This is
post-load worker-loss behavior, not interruption of an already-running kernel.
The supervisor polls under a540s deadline, retains up to4000memory samples and
stops only its own process handles on failure. Native synchronous work is not
preempted by an I/O timeout; this external supervisor is the final lab bound.

## Measurement boundaries

The optional session_rpc actor now returns at most256backend dispatch samples,
reserved according to accepted-socket limits before starting workers. Each has a
service-local owner ordinal, sequence/command/outcome/position, authenticated queue
wall and backend callback wall. Library maximum owner metadata is8. Busy/replay/
TLS failures remain separate counters; no certificate/endpoint/prompt/tensor is
published. This observability is always present when that optional API is created,
not a new normal CLI switch; its incremental overhead has not been isolated.

Queue starts after TLS authentication/header decode and ends before backend
callback. Backend includes model/cache/head/adapter work and instrumentation inside
the callback, not pure CPU time. Post-callback actor cleanup and reply I/O are
outside that duration. The analysis correlates client RPC times with anonymous
owner/sequence pairs. Residual after subtracting queue/backend includes handshake,
framing, scheduling and post-dispatch work; never label it pure network transport.

Load wall is the client start barrier through all3completed clients, including
intentional delays and replay/status/cancel/reset work. The supervised whole-harness
counter starts after private identity creation and ends after coordinator shutdown;
process launch/identity generation are not separately timed. Predicted tokens/s
uses only18main predictions at default rounds, not the2recovery predictions or
control RPCs. This is a fixed laboratory workload, not a general chat benchmark.

Memory uses nominal200ms sleeps plus observer/supervisor overhead; actual sample
timestamps and phases are in memory-samples.csv. The published anonymized
`TRANSPORT-memory.csv` copies retain only relative time, phase and combined memory;
no process IDs, addresses or paths. The analyzer reads that sibling automatically.
Published JSON also retains
5second load-window min/max resident/private bytes. Working-set sums may count
shared pages more than once. Sampling misses continuous initialization peaks and
is not an enforced OS cap. Nine completed main trajectories and final zero K/V
are evidence of bounded context lifecycle, not proof of absence of all memory leaks.
Dense weights and expert caches deliberately remain resident until shutdown.

```powershell
python benchmarks/summarize-session-load.py docs/benchmarks/session-load-results/tls.json docs/benchmarks/session-load-results/persistent.json docs/benchmarks/session-load-results/quic.json
```

The analyzer uses Python standard library only, validates owner/request/accounting
correlation and computes nearest-rank p50/p95. Default6Next samples per user mean
p95 equals the largest sample; this is not a reliable rare-tail estimate. Prompt
content is identical across clients; earlier independent ownership tests cover
separate positions, but this does not validate arbitrary-content isolation.
Transport trials are single runs in fixed order with shared hardware and
uncontrolled OS cache/thermal/external load. No speedup, SLA, physical LAN,
expanded capacity or20-node/cloud readiness claim follows. PERF-053 is the single
index of executed results, failures and remaining work.


## Executed results

All three transports pass18main plus2recovery predictions per trial, with three
cycles per user and one delayed client. Main windows116.855/104.150/111.959s are
single TLS/persistent/QUIC runs, not a controlled speed comparison. Each admits
and releases12contexts, reaches3active/1.5MiB K/V and ends at zero. Sampled combined
working set is about2.90GB and private commit about2.87GB; no leak-proof claim.
Persistent/QUIC each retire/reopen across5successful connections and1152requests,
with one deliberately failed post-load expert invocation. Metadata control RPCs
can queue for seconds behind model execution, so Next-only latency is incomplete.
The local decoded cache records0hits/1414misses, including4local loads overlapping
the injected remote failure. See PERF-053 and [saved evidence](session-load-results/).
