# ADR0038: bridge shared control sessions to existing expert peers

Status: accepted for the opt-in fixed-trace experiment, 2026-10-25.

The authenticated shared actor previously executed every expert locally. Separate
full-model peer tests already exercised expert RPC v2; combining those paths is
required before testing shared multi-user execution on independent machines.

Keep control ALPN session/1 and expert ALPN mesh-moe/2 separate. Reuse the pinned
universal Peer, RealCatalog, advertisement validation and existing TLS,
persistent TLS and QUIC implementations. A single coordinator owns both user
contexts and the outbound expert transport. Dispatch even expert IDs remotely;
odd IDs remain with the existing provider. Layer-qualified IDs are layer*64+id.
This fixed placement is an experiment, not a new scheduling policy or model API.

All expert calls remain sequential. Two clients cannot create competing
persistent connections: the single model actor serializes their token turns.
This removes the older two-coordinator persistent/QUIC experiment's connection
ownership conflict without changing worker fairness or concurrency guarantees.

Connect/Describe lazily on the first remote dispatch, preserving QUIC idle
allowance during dense-model initialization. Readiness is control-listener
readiness, not an end-to-end worker health assertion.

Remote errors propagate without implicit local fallback/retry. The actor reports
Fault and removes the failed context. Existing decoder transactional append
prevents partial K/V commit; the service deliberately discards that context
rather than retrying uncertain work. Expert calls use a ten-second transport
bound; synchronous worker loading/kernels cannot be preempted. Control reply
wait/idle/queue limits remain unchanged.

Only explicit loopback endpoints are permitted here. All trust, paths, catalog
and transport are local operator configuration. No discovery, arbitrary prompts,
public deployment, VM networking or driver changes are added. Intermediate
activations are visible to the trusted worker; TLS provides transport protection,
not confidential execution. Both processes can still access all prepared source
bundles, so this does not demonstrate disjoint-storage capacity.

Consequences: one shared dense model and independent K/V now exercise remote
experts with the actual two-step oracle and worker loss. The coordinator retains
its existing840MiB provider cache plus a420MiB catalog cache payload ceiling;
the worker has another420MiB ceiling. Catalog metadata, transient tensors,
allocator and OS working set are additional; unused cache capacity is not
resident allocation. Next introduce bounded parallel expert groups behind the
model provider boundary, preserve deterministic aggregation and compare against
this sequential baseline. Physical-machine capacity/scaling remains a later gate.

Reproduction, failures, timings and limitations: [guide](../benchmarks/shared-remote-experts.md),
PERF-051 in the single performance index.
