# ADR 0007: Optional authenticated QUIC baseline

Status: accepted as a bounded experiment, not the default.

Implement Quinn over the existing authenticated peer/model interface, retaining mandatory mutual TLS, exact certificate pinning, ALPN and protocol-v2 messages. One bidirectional stream carries one request/response, each ending in FIN. Reuse connections with the same 256-request / 60-second lifecycle and explicit failure/no-replay policy as persistent TCP. Preserve standard certificate verification; adapt existing rustls configs rather than use no-client-auth convenience helpers.

Use one long-lived Tokio runtime per endpoint behind the current synchronous API. Direct async calls are rejected and runtime destruction is nonblocking. Keep application work sequential with bounded stream credits/incoming buffers, so initial A/B isolates the transport adapter rather than also changing expert scheduling. This does not measure QUIC multiplexing benefits or Internet behavior.

All tested outputs and budgets match, but localhost timing distributions are mixed and distorted by outliers. Keep TCP/TLS as baseline and expose --quic explicitly. The added dependency/build/worker overhead and missing CPU/RSS/controlled-network results prevent production transport selection. DHT provider discovery, stable node identities and concurrent scheduling remain separate future work. See architecture/quic.md, benchmarks/quic-comparison.md and research/transport-discovery-and-fusion.md.
