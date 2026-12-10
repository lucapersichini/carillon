# ADR 0010: bounded trust sets and metadata-only replica failover

Status: accepted for synthetic loopback inference.

One pinned partner is insufficient to choose among independent replicas. Add an explicit ordered set of at most eight trusted leaf certificates. Keep one outbound root/pin per selected target, and share a server config that accepts only the explicitly listed client leaves after standard WebPKI validation. Never widen outbound target identity merely because another certificate appears in the same allowlist. Preserve existing single-partner APIs and CLI behavior outside `node`/`dht-infer`.

Select among at most four verified DHT descriptor candidates. Skip unavailable descriptors within bounded per-candidate/overall budgets, filter trust/expiry/endpoint, deduplicate endpoint/leaf while retaining the freshest lease, and probe only authenticated metadata. Static certificate order provides reproducible preference, not an optimal performance rank. Full model metadata and routed-expert availability must match before activations are sent.

After selecting a provider, execute against the validated advertisement without a second Describe. Revalidate identity and model at that API boundary. Failure after entering execution is returned without selecting another provider or replaying uncertain computation. Retrying Describe is safe metadata work; replaying Execute requires an idempotency/deduplication/session protocol that is not implemented here.

Consequences: multiple explicit inference partners and operator-prepared expert replicas work in the laboratory. Outage recovery is observable but may take seconds because DHT work and a dead preferred endpoint each consume timeout budgets. Fresh requester processes retain no health history. Existing deployments remain private/loopback-only; automatic artifact replication, cost-aware parallel scheduling, public trust/enrollment, verified accounting and mid-execution recovery remain deferred. Benchmarks must separate availability success from throughput/latency improvement.
