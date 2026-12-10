# One process owns discovery and expert serving

`mesh-peer node` combines the existing universal `Peer` inference runtime with a lifecycle-managed TLS listener and Kademlia discovery. It is an explicit, duration-bounded loopback laboratory command, not an installed background service. It adds no numerical backend or dependency. Existing `serve`, `dht-node`, `dht-lookup` and `dht-infer` remain available for isolated experiments.

```sh
mesh-peer init-node node-a
mesh-peer init-node node-b
# Prepare compatible synthetic expert stores first. Certificates are public;
# distribute them through a trusted channel, never distribute private keys.
mesh-peer node --node-dir node-a --catalog store-a --trusted-cert node-b/cert.der --provide even --seconds 180 --cache-budget-mib 16
# Use the discovery_address printed in node-a's NODE_READY JSON:
mesh-peer node --node-dir node-b --catalog store-b --trusted-cert node-a/cert.der --provide odd --bootstrap A_DISCOVERY_ADDRESS --seconds 180 --cache-budget-mib 16
```

Each node accepts authenticated requests only from its explicitly listed certificates (repeat --trusted-cert, maximum eight distinct leaves). Its inference address is the actual bound listener address, including an OS-assigned port when `--listen 127.0.0.1:0` is used. Discovery uses TCP/Noise/Yamux; this command serves one-shot TCP/mutual TLS. QUIC and persistent inference sessions remain selectable through `serve`; their integration with this lifecycle is deferred. `Peer` still supports requesting and serving through the same library. The command does not yet expose a local chat/request API or independently execute a user inference while running; that is a future daemon interface, not a separate public client class.

## Startup and advertised state

The command validates flags, duration, endpoint policy, bootstrap identity/address, trust files, persistent node key, model/router and catalog limits before creating network listeners. It opens one `CachedModel`: artifact IDs and execution weights refer to the same immutable expected manifest. No separate mutable reopen supplies the advertisement. `--provide none|all|even|odd` defaults to none; at most 32 experts can be offered from a catalog of at most 64.

Every offered expert is acquired through the integrity-checking cache before networking, one at a time, then its unpinned decoded payload is evicted. Missing, corrupt or oversized offered weights fail startup. Unoffered expert files need not exist. This preflight reads the offered bank but requires only one expert's decoded payload at a time, within the configured cache budget. It increases startup time and cache load/I/O counters; it also warms the OS file cache. It is not lazy cold-SSD startup, a whole-process RSS limit or permanent proof of future file availability. The expected hashes still validate every subsequent disk load.

Once the inference worker reports readiness, `NODE_READY` emits JSON with stable node ID, TLS leaf ID, actual inference/discovery addresses and the serving subset. Expert provider keys derive exclusively from that same `Peer.advertisement()` subset. A signed descriptor is refreshed only while the worker is running. `NODE_PUBLICATION_PROGRESS` means cumulative successful publication operations have advanced; it does not assert distinct-key quorum, complete remote replication, verified computation or endpoint reachability. Use direct lookup and authenticated inference for those availability checks.

## Ownership, shutdown and failures

One owner holds both the DHT swarm and `ManagedTlsServer`. It stops refreshing and drops discovery when the serving duration expires, the TLS worker exits/errors, an observed expert load fails, or the orchestration encounters an error. Normal completion drops the swarm before stopping/joining inference. Error paths also stop/join the worker through its RAII guard. Old remote provider records can remain until TTL; no instantaneous global withdrawal or crash notification is claimed.

The TLS service has one worker, sequential execution, nonblocking accept and an explicit accepted-connection limit. Failed TLS handshakes count toward that limit. Its `accepted/completed/failed` counters describe connection processing; `completed` can include an application-level expert failure reply and never means verified useful contribution. Ordinary malformed requests are logged and rejected without automatically killing the service. The owner separately observes cache load errors and stops the node, including when the failing request was the last permitted connection.

Stopping sets a cancellation flag, shuts down any registered active socket, wakes the accept loop and joins the worker once. Registration and cancellation are synchronized; the mutex is not held during I/O. On the tested Windows host, shutdown of a socket clone alone did not promptly interrupt an already blocked read. The managed path therefore retries socket timeout slices of at most 50 ms while preserving the original absolute request deadline and checking cancellation. Cancelled I/O returns `ConnectionAborted`, not `Interrupted`, so generic retry loops do not swallow it. Legacy plaintext/TLS/session paths retain their original full-deadline behavior with no polling token. Stop/Drop interrupt stalled TLS handshakes and authenticated request reads in tests. CPU kernels and synchronous file reads are not preempted; shutdown waits for those operations and has no universal hard deadline.

`--seconds` defaults to 30 (1..3600), `--ttl-secs` to 10 (2..300), `--max-connections` to 1000 (1..1,000,000). Cache/router budgets default to 16 MiB each, with checked numeric conversion; the cache must hold one expert. The serving duration starts after preflight/readiness and excludes startup. Metadata/handshake I/O uses a two-second deadline. DHT bounds and trust limitations remain those in discovery.md. Normal completion emits `node-summary` JSON with reason, startup/serving timings, service counters, discovery counters and cache metrics. An observed storage error emits a summary and exits nonzero.

There is no graceful Ctrl-C protocol, OS service install, public enrollment, NAT/relay support or automatic background contribution. Killing the process closes its sockets; remote advertisements age out. Health-driven artifact removal, mid-execution recovery, concurrent dispatch, resource accounting and local control API remain future work.


The subsequent trust-set increment adds multiple explicit inference partners and pre-execution replica selection; see replica-selection.md and ADR0010. Each outgoing transport retains one selected leaf pin.
