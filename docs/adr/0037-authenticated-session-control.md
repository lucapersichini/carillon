# ADR0037: bounded authenticated control actor around the shared pool

Status: accepted experimental library/loopback example; not a public service.

Keep session control separate from expert protocol v2 under explicit TLS1.3 ALPN
and leaf pins. Use fixed frames, certificate-bound contexts, per-identity sequence
checks, expected-position appends, one in-flight RPC per owner and bounded FIFO
admission. One numerical actor borrows shared model weights; I/O workers do not
execute the model or expose filesystem operations.

Extend the pool with paused admission/pause/resume so idle contexts retain budget
without blocking ready work. Add explicit cancellation and idle leases, excluding
authenticated pending work from idle expiry. Returned timeout/abandonment cleanup
cannot preempt synchronous callbacks. Do not promise wall-time fairness, response
delivery exactly once, OS resource quotas or adversarial-network readiness.

Validate two authenticated identities on the real fixed two-step model trace,
plus malformed/trust/replay/capacity/queue/timeout tests with a controlled backend.
No new checkpoint downloads or infrastructure. Preserve failed socket/compile
experiments and distinguish queue/model preparation from transport latency.
See [reproduction and limits](../benchmarks/authenticated-sessions.md), PERF-050.

Next integrate optional remote expert dispatch into shared control sessions,
parallel expert groups and longer/diverse model traces before physical LAN scale.
