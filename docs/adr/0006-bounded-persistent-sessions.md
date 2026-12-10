# ADR 0006: Persistent TCP/TLS baseline before QUIC comparison

Status: accepted as an explicit experimental mode.

Per-expert TCP connections and full TLS handshakes made small synthetic workloads disproportionately expensive. Add one bounded sequential connection per transport instance, preserving the numerical/storage interfaces and wire v2 framing. Keep one-request mode for comparison. Require --persistent at both ends; disable replay/retry, 0-RTT and resumption. Apply per-operation deadlines, request correlation, a 256-frame limit, 60-second lifetime cap and explicit error invalidation. Use try_lock for concurrent invocation admission.

Benchmarks show lower repeated latency in the measured localhost runs and verify one authenticated connection for each 20-iteration workload. They do not establish physical LAN, multi-peer fairness or QUIC performance. Server idle limits can close a session earlier, and synchronous work is not cancelled. Concurrent fair service and multiplexing require further architecture work.

User-requested next evaluation includes QUIC, mandatory DHT expert-provider discovery for future cooperative nodes, Candle, reduced copies/mmap and operator fusion. Keep TCP/TLS persistent as the fair QUIC baseline. Record feasibility and pinned upstream evidence separately in research/transport-discovery-and-fusion.md; no such dependency is silently introduced by this ADR.
