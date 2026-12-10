# QUIC versus persistent TCP with identical mutual TLS

Measured 2026-10-22, Intel i7-1355U / approximately 32 GiB RAM, Windows 10.0.26300, Rust 1.98.1 release build. Two independent processes on one host, loopback TCP versus UDP. Both use rustls0.23.46/ring, the same generated identity format and exact certificate pairing, protocol-v2 messages, pure Rust reference f32 experts, no quantization, sixteen experts, top-k2, seed42 and complementary parity expert stores. OS page cache, thermal state and background contention are uncontrolled.

QUIC packages: quinn0.11.12, quinn-proto0.11.19, quinn-udp0.5.16, Tokio1.54.1. QUIC owns two runtime workers per endpoint; TCP's synchronous adapter does not. Application expert execution is sequential in both. Four QUIC bidirectional stream credits allow transport retirement; this is not a concurrent dispatch benchmark. Settings are in ../architecture/quic.md. Construction of the transport/runtime precedes invocation timing, so cold runtime startup cost is excluded; CPU/RSS and throughput under concurrency were not measured.

```powershell
./benchmarks/cached-peers.ps1 -Iterations 20 -Tls -Persistent -ReportPrefix quic-comparison
./benchmarks/cached-peers.ps1 -Iterations 20 -Quic -ReportPrefix quic-comparison
```

TCP was measured first, then QUIC, without randomized trial order or confidence intervals. Each shape measures one invocation with empty application caches and nineteen repeats of the same input. First invocation includes connection establishment, authentication and expert loading but does not guarantee a cold physical SSD. p50/p95/p99 use nearest rank; with only nineteen warm samples both p95 and p99 are the maximum, not stable tail estimates.

| Input / hidden | Remote experts | TCP warm mean ms | QUIC warm mean ms | TCP p50 ms | QUIC p50 ms | TCP p95 ms | QUIC p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 / 128 | 2 | 0.8961 | 1.0809 | 0.6999 | 0.7652 | 3.0461 | 2.9510 |
| 128 / 512 | 2 | 7.1340 | 1.1075 | 0.9682 | 0.7658 | 100.3247 | 3.5070 |
| 512 / 2048 | 1 | 7.1444 | 3.4947 | 2.5365 | 3.3722 | 83.4032 | 5.8941 |

The TCP medium/large means are strongly affected by individual 100/83 ms samples. QUIC has lower means there, but TCP's largest-shape median is lower. These samples cannot establish that QUIC is generally faster or that the outliers are caused by TCP. Keep TCP/TLS baseline and QUIC optional until repeated, controlled tests resolve those effects.

Raw [TCP+TLS](quic-comparison-tls13-mtls-persistent.json) and [QUIC](quic-comparison-quic-mtls-persistent.json) include every invocation, cold timing, quantile summaries, host/storage metadata and cumulative cache/session metrics. All 120 outputs matched the local reference with maximum absolute error 0. Each workload used one authenticated connection for 60 streams/messages on small/medium shapes and 40 on large, without failures. Payload cache peaks respected both peer budgets. These are weight-payload counters, not process RSS.

Validation: workspace build, fmt check, Clippy with warnings denied and 87 tests passed on Windows. Socket/QUIC/identity ACL tests ran outside the restrictive sandbox. The new tests include mandatory client authentication, same-key different-leaf pin rejection, wrong ALPN/trust, malformed requests/replies, timeouts and recovery, deadline near session expiry, safe runtime destruction in an async context, partial expert files and 260-request rollover across two connections. Linux CI is checked through the PR separately.

Next: true parallel dispatch/stream-isolation experiment (matched concurrent TCP baseline), controlled RTT/loss, repeated trial ordering, CPU/working-set/packet/serialization profiling, cold runtime initialization, bounded incoming saturation and two independent hosts. No physical LAN, VM, NAT traversal or Internet result is claimed. This experiment neither implements DHT discovery nor validates end-to-end real-model inference.

Follow-up on independent hosts: [routed TCP/QUIC comparison](routed-transports.md)
now verifies360 outputs across three shapes with alternating trial order, explicit
connection timing and persistent Ping. Startup is lower for QUIC in that batch;
steady inference results are mixed. The earlier loopback data above is preserved.
