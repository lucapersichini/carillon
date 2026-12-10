# Bounded local/remote expert groups

The optional real session-service can now execute local odd expert IDs while a
single remote lane executes even IDs. Routing uses actual current activations;
no oracle route is used to schedule work. The same shared dense model, independent
K/V contexts, two predictions and complete output checks remain. Expert results
are aggregated by ascending ID, independent of lane completion order.

```powershell
cargo build -p mesh-peer --example session-service --example full-model-peer --features model-generation --release --locked
./benchmarks/session-service.ps1 -Source VERIFIED_GENERATION_FIXTURE -Catalog VERIFIED_FLAT_CATALOG -ExpertTransport tls -ParallelExperts -Output .local-lab/groups-parallel
```

Requires existing verified fixtures/catalog, release mesh-peer identity binary,
Windows/PowerShell7. No download, Python, GPU, VM provisioning or host changes.
The switch defaults off; omit it for the scalar reference using the same peer
placement. -ParallelExperts without -Catalog is rejected. Persistent TLS and
QUIC can be selected through the existing -ExpertTransport option; all expert
traffic retains pinned mutual authentication. Control protocol is unchanged.
The raw server syntax adds an optional trailing `parallel` after all five remote
configuration arguments. Omit the feature/API/example to disable entirely.

Library APIs: execute_sparse_grouped(router,input,top_k,normalization,budget,group)
invokes group(sorted_selected_ids,input) once per token; grouped_workspace_extra
reports extra result/ID payload. DecoderStackSession::grouped_workspace_bytes
reports current context-dependent workspace. append_grouped_with on the stack
session/pool keeps the existing final-completion transaction. These are optional
Rust APIs, not ordinary CLI model support. The provider owns concurrency and its
own memory/compute admission; library group dispatch itself creates no threads.

The fixed adapter admits at most8selected experts per group, with one active
local lane and one scoped remote lane. Each lane executes its IDs sequentially;
no more than one remote helper thread exists per active actor. There is no
cross-user model parallelism or global OS quota. Homogeneous groups run without
a helper. Every remote job is joined, including on returned local errors; remote
panic becomes an error. Already executing synchronous CPU/loading cannot be
preempted and local panics are outside this contract. Worker errors discard the
failed user context without automatic retry or fallback. Control45second reply,
5second idle and existing10second per-transport-operation bounds remain.

Eight2048-wide outputs require65536bytes of F32 payload per group, plus vector/
ID metadata. The conservative grouped stack budget sums extras across16layers
and is admitted within the existing16MiB decoder workspace. This does not include
provider weights/scratch, allocator or thread stacks; cache ceilings are unchanged
from PERF-051 and are not RSS limits. Activations are visible to the pinned worker.
Owned-process cleanup, private identities and loopback restriction remain as in
[the sequential guide](shared-remote-experts.md).

The harness requires16completed groups and at least one mixed group per predicted
token, oracle parity, session isolation/replay/position/trust/capacity/expiry and
two worker-loss checks. Lane durations include weight preparation and blocking
transport; they overlap and are nested in dispatch/token wall. They must not be
summed as request latency or described as pure CPU time/network overhead. Thread
setup/join is included in dispatch wall, not separately isolated.

The TLS comparison uses parallel/scalar/scalar/parallel order with fresh processes
and two clients per run, keeping the same binary/placement/budgets. Persistent TLS
and QUIC parallel trials validate behavior only, without matched scalar samples
in this campaign. Host load, thermal behavior and OS page cache are not controlled;
fresh process LRU is not cold SSD. All processes still share one physical host,
so this cannot establish physical LAN speedup, capacity scaling or cloud readiness.

Tests cover identical scalar/grouped output bits and route order, pre-dispatch
budget rejection, overflow and malformed results; group errors and nonempty-prefix head
errors preserve all K/V positions, rotate turns and allow explicit scalar-parity
retry. Bounded-channel rendezvous proves concurrent lanes with timeouts; returned
local error still joins remote work, and remote panic becomes an error. CI runs
the example tests on Windows/Linux without model download. Results, unsuccessful
experiments and validation costs are indexed in PERF-052.


## Executed observations

The four TLS windows are27.693s parallel,35.359s scalar,40.014s scalar and25.811s
parallel. Means26.752s/37.687s give an observed29.0% reduction in this small
same-host sample, with combined sampled memory around2.89GB in both modes.
There is no confidence interval, controlled host load or physical LAN evidence.
Parallel persistent TLS23.640s and QUIC22.918s are correctness samples, not a
matched transport comparison. All six runs pass reference/session/worker-loss
checks. [PERF-052](performance-index.md) records nested timing boundaries,
unsuccessful development tests and validation costs; [raw numerical evidence](parallel-group-results/)
retains every sample and the calculated summary.
