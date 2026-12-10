# ADR 0043: bounded real groups across two remote providers

Status: accepted for an opt-in development example, 2026-10-26.

The cloud pilot checked real OLMoE against each provider separately. Its
sequential expert calls did not use both remote providers for one token. Existing
generic grouped sparse/decoder APIs and the two-lane session laboratory establish
ordered aggregation and transactional K/V commits; extend that foundation before
adding discovery or a larger cloud fleet.

Add `multi-model-peer` behind the existing `model-generation` feature. Odd
expert IDs run locally; even IDs are split by modulo four between two distinct
pinned peers. This is fixed placement in the OLMoE example, not a model-specific
rule in the inference engine. Actual activation routing selects at most eight
experts. Each group executes one local lane and up to two remote lanes, with no
more than two scoped helper threads. Within each lane calls remain sequential.
Results are joined, checked, sorted by expert ID and aggregated deterministically.
The serial comparator uses the same three roles and ascending expert order.

Reuse the existing fixed-trace generation/oracle through an optional grouped
callback, retaining the scalar path, full vocabulary checks, rejected head-budget
append and K/V rollback verification. No numerical tolerance changes. Remote
metadata must exactly match the selected model/shard inventory and TLS identity;
duplicate addresses, shards and pinned identities are rejected before decoding.
Default endpoints remain loopback; the existing explicit `--private-lab` permits
RFC1918 IPv4 without permitting public/wildcard/link-local destinations.

Every remote helper is joined before a returned local/remote error is propagated,
including remote panics. Already executing synchronous compute/loading is not
preempted, and a local panic is outside the returned-error contract. Per-RPC
timeout is ten seconds; the development supervisor separately bounds native
processes and kills only handles it created. There is no transparent token retry,
replica fallback or new global CPU/RAM admission system. Transport runtime threads
are separate from the two dispatcher helpers.

Keep production/default CLI and session-service behavior unchanged. The example
does not yet integrate multiple providers into shared multi-user sessions or the
adaptive scheduler. No DHT policy, peer discovery, driver, VM or cloud resource
changes. CPU-only reference F32 remains the numerical backend.

Validation and measurements are in [the guide](../benchmarks/real-multi-provider.md)
and PERF-067. Three processes/hardlinked disjoint stores on one host demonstrate
same-token parallel execution, not independent-machine capacity or LAN scaling.
