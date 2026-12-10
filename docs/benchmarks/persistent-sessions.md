# Reused TCP/TLS sessions versus one request per connection

Measured 2026-10-22 on the same i7-1355U / approximately 32 GiB Windows host, Rust 1.98.1, release profile, pure Rust reference f32, no quantization. Two independent localhost processes use complementary parity expert files. Sixteen experts, top-k 2, seed 42 and identical shapes/caches match the cached-peer benchmark. This is a single-host experiment with uncontrolled OS page cache, temperature and background contention.

Reproduce all four modes:

```powershell
./benchmarks/cached-peers.ps1 -Iterations 20 -ReportPrefix transport-sessions
./benchmarks/cached-peers.ps1 -Iterations 20 -Tls -ReportPrefix transport-sessions
./benchmarks/cached-peers.ps1 -Iterations 20 -Persistent -ReportPrefix transport-sessions
./benchmarks/cached-peers.ps1 -Iterations 20 -Tls -Persistent -ReportPrefix transport-sessions
```

Each run measures one application-cache-cold invocation and 19 repeats; preparation can warm OS file cache. The table shows repeated means, excluding the first invocation. Order was plaintext one-shot, TLS one-shot, plaintext persistent, TLS persistent. No confidence intervals or randomized trials; outliers in raw timing make precise speedup ratios inappropriate. Local baselines remain single reference invocations rather than matched steady-state samples.

| Input / hidden | Remote experts | Plaintext one-shot ms | Plaintext persistent ms | TLS one-shot ms | TLS persistent ms |
|---|---:|---:|---:|---:|---:|
| 32 / 128 | 2 | 1.7142 | 0.7446 | 21.4545 | 0.8318 |
| 128 / 512 | 2 | 2.0515 | 0.7051 | 6.3296 | 0.6892 |
| 512 / 2048 | 1 | 13.1815 | 4.2726 | 5.8263 | 3.2182 |

Raw reports: [plaintext one-shot](transport-sessions-loopback-plaintext-one-shot.json), [plaintext persistent](transport-sessions-loopback-plaintext-persistent.json), [TLS one-shot](transport-sessions-tls13-mtls-one-shot.json), [TLS persistent](transport-sessions-tls13-mtls-persistent.json). They include every invocation's timing, error checks and both caches' final payload accounting.

All 240 outputs matched their local reference (max absolute error 0); cache payload peaks stayed within budget. Each persistent workload established exactly one connection for 60 frames (two remote experts) or 40 (one remote expert), with zero transport failures. Remaining frames reused that connection. One-shot workloads use 60 or 40 connections respectively by the server's configured completion limit. The strongest direct result is eliminating repeated TCP setup/full mutual TLS handshakes; latency samples also decreased, but do not establish a stable universal multiplier or end-to-end LLM speedup.

Workspace build, fmt, Clippy with warnings denied and 75 tests passed on Windows. New tests include framed EOF, invalid/timeout replies, expired connections, non-replayed failures, busy admission, idle closure, untrusted TLS before weights, partial stores and 260 requests across a 256-request rollover. Socket and Windows identity/ACL tests ran outside the restrictive sandbox. Independent-host/VM tests, QUIC, parallel expert scheduling and total RSS measurement remain pending. Persistent connections occupy the sequential server until bounded close/idle expiry; this is not a scalable public service yet.
