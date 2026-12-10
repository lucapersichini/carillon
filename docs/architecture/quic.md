# Experimental authenticated QUIC transport

`mesh-peer --quic` opts into Quinn 0.11.12 over UDP. It requires the existing three TLS identity/trust flags at both endpoints and rejects --persistent, since this mode already reuses connections. Plaintext QUIC and automatic TCP fallback are absent. TCP/TLS remains the baseline/default transport family.

The same QuicTransport supports requesting and explicit serving, with the same Peer, model/cache handles, static routing and protocol-v2 messages. An endpoint owns one two-worker Tokio runtime for its lifetime; a runtime is not created per request. The current Transport interface is synchronous: invoke/bind/serve reject calls directly inside an async runtime, while Drop shuts down its owned runtime without blocking and is safe there. An async caller can use a blocking boundary; a native asynchronous runtime interface is future work.

TLS configs are adapted from the existing mandatory mTLS implementation using QuicClientConfig/QuicServerConfig. Quinn convenience helpers that configure no client authentication are not used. Standard certificate validation, mesh-peer SAN, TLS1.3, exact leaf-certificate pin and ALPN mesh-moe/2 complete before opening/accepting application streams. Advertisement identity is still checked against the transport pin. Early data, resumption/tickets and into_0rtt are not enabled. UDP address migration is explicitly disabled in this experiment. Activation privacy limitations are unchanged.

## Framing, deadlines and ownership

Each invocation opens one bidirectional stream. Request and response each carry exactly one existing length-prefixed v2 frame followed by FIN. Length is validated against MAX_FRAME before allocating the body; truncated prefix/body and bytes after a complete frame fail. Finite tensor/dimension limits still apply. This keeps the same application messages as TCP but adds stream-level end-of-message validation. QUIC chunks are not assumed to correspond to frames; this path is not zero-copy.

One transport admits one synchronous request at a time with try_lock; concurrent calls return WouldBlock. Each request deadline includes connect, handshake, stream opening, complete request/response and FIN. A reused request is capped by the connection's original 60-second maximum lifetime. The client conservatively expires reuse at the preceding operation deadline, and rotates after 256 requests or a known closed/address-changed connection. An error discards the connection, including partially read streams; no application work is replayed automatically. The failed peer/request result remains explicit.

The server processes one authenticated connection and one application request at a time, without spawning request/handshake tasks. Each connection handles at most 256 streams, a 60-second application lifetime and per-operation deadlines. Handshake has its own timeout. At the request cap, the final response is acknowledged before closing; client rollover retains the retired handle during the new handshake so the final ACK can progress. CPU execution/disk I/O is synchronous and not preempted by network timers. The listener intentionally waits for connections until its explicit connection count is reached. Sequential service and cross-peer fairness remain prototype limitations.

## Resource configuration

Pending Incoming objects: 16; pre-accept buffer: 64 KiB per pending connection / 1 MiB aggregate. These exclude first packets and transport metadata and are not a global RSS limit. Only one accepted handshake/application connection is processed at a time, so there is no unbounded queue of spawned tasks. Closing/draining connections and transport internals retain their own state; global process memory/CPU enforcement under sustained attack is not established.

Stream credits: four bidirectional, zero unidirectional; stream receive window MAX_FRAME+4, aggregate receive/send windows twice that. Four transport credits allow FIN acknowledgement/retirement without artificially blocking every next sequential request; they do not enable parallel expert dispatch. QUIC application DATAGRAM is disabled. Transport idle timeout is two seconds. These settings bound selected buffers, not total process memory, OS buffers or expert payload; cache budgets remain separate. Defaults for congestion/loss recovery remain upstream Quinn settings. Saturation, malicious connection churn, NAT/relay and Internet deployment require further experiments; there is no public network service.

## CLI

```sh
mesh-peer serve 127.0.0.1:7777 1 even --cache-dir ./store-b --cache-budget-mib 17 --quic --tls-cert ./b/cert.der --tls-key ./b/key.der --trust-cert ./a/cert.der
mesh-peer run-distributed 127.0.0.1:7777 --cache-dir ./store-a --cache-budget-mib 17 --iterations 20 --quic --tls-cert ./a/cert.der --tls-key ./a/key.der --trust-cert ./b/cert.der
```

READY reports the UDP endpoint in QUIC mode. The requesting process binds an ephemeral UDP endpoint; it does not dispatch experts without explicit serve. The server's limit counts incoming connection attempts, including handshake failures, not streams. JSON transport is quic-mtls and session counters share the TCP persistent schema. A 20-iteration workload uses 40 or 60 streams over one connection. Tests cover partial stores, output identity, rollover, invalid/missing client certificates, wrong server trust, same-key different-leaf pin rejection, ALPN, malformed/truncated/trailing frames, stalled requests, deadline caps, correlation errors, busy admission, recovery and async-context destruction.

## Decision

Keep QUIC experimental. Executed loopback sequential comparison is in ../benchmarks/quic-comparison.md. It does not establish a transport winner: median results are mixed and TCP outliers distort means. Parallel request execution, stream isolation under loss, CPU/RSS profiling, cold runtime initialization, address validation/retry, physical LAN and independent hardware remain unmeasured. Required DHT discovery and stable node identity binding are separate next work, not implemented here.

## Connection timing counters

Session JSON now includes cumulative `setup_us` for successful connection
establishment, nested inside invocation/first-Ping timing. It excludes transport
construction, QUIC runtime creation, failed setup and subsequent application
request/response. TCP additionally exposes `tcp_connect_us`, the measured TCP
connect portion; `setup_us - tcp_connect_us` is the remaining client-side TLS
configuration/handshake/pin verification work, not pure cryptographic CPU time.
QUIC reports `tcp_connect_us: null` because transport and authentication are
integrated; its setup timer covers Quinn connect through local identity/ALPN
verification. Server processing of the client's final flight can still affect
the first application reply. Do not add these nested counters to Ping latency,
interpret client handshake completion as a server timestamp, or infer per-hop
network latency. Reused requests leave setup counters unchanged. Counters do not
change authentication, timeouts, replay behavior or the wire protocol.
