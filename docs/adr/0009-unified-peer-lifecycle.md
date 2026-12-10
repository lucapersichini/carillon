# ADR 0009: one owner for inference and provider publication

Status: accepted for the synthetic loopback laboratory.

Separate `serve` and `dht-node` processes can outlive each other and require operators to duplicate serving subsets and endpoint configuration. Add `mesh-peer node`, which owns the actual TLS listener, the universal `Peer` and the DHT swarm. Derive artifact keys from the execution model's single manifest and the peer's actual advertised subset. Check offered weights before opening the network, within a one-expert-at-a-time payload bound. Do not silently advertise files merely because their paths exist.

Use the existing sequential TLS executor behind a managed worker rather than perform blocking socket/model work on the DHT polling task. Startup confirms the worker is ready; timers, service termination and observed storage failures cease further refresh. RAII cleanup cancels I/O and joins the worker on error. A cumulative publication counter is named progress, not complete publication acknowledgement. Remote DHT records remain eventual hints subject to TTL, even after local shutdown.

Initial Windows testing disproved the assumption that shutdown of a cloned socket always interrupts blocked reads promptly. Add optional cancellation-aware socket polling only to the managed TLS path. Retry 50-ms timeout slices while preserving the absolute deadline; keep existing transports unchanged when no token is present. Test both stalled handshake and stalled authenticated request, explicit stop and Drop. Do not claim CPU or synchronous filesystem preemption.

Consequences: a single-process provider no longer needs a separately configured DHT publisher, startup performs integrity I/O over the offered experts, and one additional worker owns sequential TLS execution alongside the existing two-worker discovery runtime. The command remains opt-in and loopback-only, with one explicitly paired inference certificate. Local control/chat API, managed QUIC/persistent sessions, multiple trusted partners, public bootstrap/NAT, cost-aware scheduling and verified contribution are deferred. No throughput improvement is claimed for this lifecycle change.
