# Shared sessions with a separate expert worker

The optional session-service adapter can now dispatch even expert IDs across all
16real OLMoE layers to a separate existing universal-peer process. Two pinned
control clients retain independent K/V while borrowing the same dense stack,
head and local provider. This remains the fixed prompt and two greedy predictions
510 ->806 ->2181; it is not arbitrary chat or full-checkpoint loading.

```powershell
cargo build -p mesh-peer --example session-service --example full-model-peer --features model-generation --release --locked
cargo build -p mesh-peer --bin mesh-peer --release --locked
./benchmarks/session-service.ps1 -Source VERIFIED_GENERATION_FIXTURE -Catalog VERIFIED_FLAT_CATALOG -ExpertTransport tls -Output .local-lab/shared-remote-tls
```

Windows/PowerShell7, existing verified PERF-048 bundles/flat catalog and release
binaries are required. No model download or Python runtime is used. Select
`-ExpertTransport persistent` or `quic` explicitly; default is `tls`. Omit
`-Catalog` to retain the original all-local model path. Disable entirely by not
running the example; normal CLI and expert protocol defaults do not change.

Raw server syntax extends the existing control command:
`session-service serve ROOT IDENTITY TRUST_A TRUST_B TRUST_C CONTROL_ADDRESS STOP_FILE [CATALOG EXPERT_IDENTITY EXPERT_TRUST EXPERT_ADDRESS tls|persistent|quic]`.
All five optional remote arguments are required together; the separate
[parallel extension](parallel-expert-groups.md) can append `parallel`. The peer advertisement and
first connection are obtained lazily on the first remote expert, after model
loading/client admission; readiness only confirms the control listener. This
avoids consuming QUIC's2second idle allowance during model initialization. Both listener and expert
endpoint must be loopback. The example rejects unsupported transports and invalid
coordinates before dispatch. Its development client adds
`session-service fault IDENTITY TRUST_SERVER CONTROL_ADDRESS`: after operator
worker termination it admits a fresh context, requires Next to return Fault,
then Status to return NotOpen. No automatic retry or local fallback occurs.

The harness creates fresh private identities, markers and retained JSON/logs in
a new ignored output directory, launches hidden processes and samples their
combined working sets at100ms. It starts two control clients before a barrier,
checks third-session rejection/untrusted TLS, four real predictions with complete
logit/hidden comparisons, replay/stale positions, cancellation and idle expiry.
It then stops only its owned expert worker and tests failure cleanup for both
client identities. Graceful coordinator shutdown must report zero contexts/K/V.
Cleanup only stops handles created by this invocation; it removes no files and
changes no VM, firewall, host driver or shared machine. Bind races fail visibly.
QUIC reserves an ephemeral UDP port; TCP modes reserve TCP ports.

## Bounds and interpretation

By default the coordinator serializes token turns and expert callbacks.
The optional [bounded group extension](parallel-expert-groups.md) overlaps local/
remote lanes within a token while retaining serialized turns. Persistent/QUIC
therefore have one outbound connection owner serving both sessions, unlike two
independent coordinators holding sequential worker connections. No parallel
expert kernels or transport multiplexing improvement is claimed here.

Control limits remain4workers/2queued/64accepted,2second I/O,45second reply,
5second idle and180second service lifetime. Expert transport calls are bounded
at10seconds per transport operation; the first remote expert can additionally
perform a bounded Describe before Execute. Synchronous disk/decode/CPU callbacks are not forcibly interrupted.
The worker uses existing1024-TLS-connection or1persistent/QUIC-connection limits.
No new admission quota, public trust/discovery or OS resource cap is introduced.

Local provider cache ceiling840MiB, coordinator catalog cache420MiB and remote
worker catalog cache420MiB are payload ceilings, not an OS resident-memory cap.
The local provider still has access to all prepared bundles; fixed routing sends
even IDs remotely, with no fallback. This is not disjoint source storage, a full
7B-checkpoint deployment, or proof of increased model capacity. Both processes
share physical CPU, disk and memory/page cache. Activations are visible to the
pinned worker; generated tokens remain visible to the pinned session owner.

Generation wall spans the common client barrier through both completed
trajectories, including replay/status/cancel. It excludes model initialization,
intentional idle-expiry wait and worker-failure checks. Token wall includes local
preparation/computation and remote work. Nested remote invocation wall includes
transport, remote weight loading/decode, execution and response; it is not pure
wire latency and must not be added again to token wall. Local provider timing
excludes remote preparation/compute. Failure times include client control and
any local work before encountering a remote expert.

One recorded trial per transport has no randomized order, thermal/page-cache or
external-load control. Different partitions change working set/cache behavior;
comparison against PERF-050 cannot isolate network overhead or prove speedup.
Evidence and retained unsuccessful experiments are indexed in PERF-051. Longer
traces, concurrent expert groups and independent-machine tests remain pending.


## Executed results

All four modes pass the same four-prediction oracle and session checks. The three
remote modes also pass two worker-loss/context-release checks. The single final
samples take24.286s TLS,25.781s persistent TLS and44.702s QUIC, versus24.159s
all-local. Combined sampled resident memory is about2.89GB remote and2.43GB
local. QUIC is slower in this observation; differing initialization/preparation
costs and uncontrolled host conditions prevent assigning the difference to
transport. No speedup is claimed. See [PERF-051](performance-index.md) and
[full numerical evidence](shared-remote-results/) for boundaries, failures and
limitations. These are development fixed-trace timings, not a chat benchmark.
