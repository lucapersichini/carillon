# Independent cached peer processes

Measured 2026-10-22 (Europe/Rome; raw timestamps use UTC). Intel i7-1355U, approximately 32 GiB RAM, Windows 10.0.26300, Rust 1.98.1, release profile. All numerical execution uses the pure Rust f32 reference backend, without quantization. Stores are generated on workspace C:; physical storage inventory is in each report. Two processes share one host and use TCP loopback. This is not a LAN or VM measurement.

```powershell
./benchmarks/cached-peers.ps1 -Iterations 20
./benchmarks/cached-peers.ps1 -Iterations 20 -Tls
```

The script generates two independent stores, keeps complementary parity subsets (eight of sixteen expert files each) and uses top-k 2 / seed 42. The remote subset contains the first selected expert; for the two smaller shapes both selected experts share that parity and execute remotely. The largest shape executes one expert per process. There are no concurrent expert invocations. Each invocation opens fresh TCP connections for Describe and each remote expert; TLS repeats full mutual-authentication handshakes. Cache budgets are rounded up to MiB for two expert payloads. The repeated input intentionally exercises warm reuse.

Raw per-iteration timing and cumulative cache counters: [plaintext](cached-peers-loopback-plaintext.json), [mutual TLS](cached-peers-tls13-mtls.json). Each experiment measures one invocation with empty application caches and nineteen subsequent invocations. The OS page cache is uncontrolled; preparation and reference inference can warm it. The first invocation is not physical cold-disk performance. CPU frequency, antivirus and background contention are uncontrolled; single-run samples have no confidence intervals.

| Input / hidden | Remote experts | Transport | First invocation ms | Repeated mean ms | One local reference invocation ms |
|---|---:|---|---:|---:|---:|
| 32 / 128 | 2 | loopback plaintext | 7.7806 | 2.1204 | 0.0272 |
| 32 / 128 | 2 | mutual TLS | 14.2857 | 6.8623 | 0.0209 |
| 128 / 512 | 2 | loopback plaintext | 10.5926 | 3.8432 | 0.2272 |
| 128 / 512 | 2 | mutual TLS | 25.6529 | 10.0471 | 0.2502 |
| 512 / 2048 | 1 | loopback plaintext | 66.3401 | 8.0314 | 7.1615 |
| 512 / 2048 | 1 | mutual TLS | 85.1956 | 15.6485 | 4.9080 |

All 120 distributed outputs matched the local reference, with measured maximum absolute error 0. Both processes' payload peaks stayed within configured cache budgets. Small and medium shapes loaded two experts at the provider and none at the requester; the largest loaded exactly one per process, with 19 warm hits per process. Its full sixteen-expert payload would be approximately 128 MiB; each live cache's measured accounting peak was 8,398,848 bytes. This excludes router, allocator, executable, backend workspace and OS page cache; it is not a measurement of total RSS or disk-cache memory.

The benefit demonstrated is partitioned weight storage and bounded application weight residency with correct results. Distributed latency was higher than the single local reference invocation for every measured shape. The local baseline is a single invocation, not a statistically matched repeated sample, so precise slowdown ratios are inappropriate. TLS cost, sequential request scheduling and connection setup make small experts unattractive in this design. More peers cannot be assumed to help.

Validation: workspace build, fmt, Clippy with warnings denied, 64 tests passed on Windows, including independent plaintext/TLS processes with absent complementary files, all selected experts remote with no local expert files, remote corruption propagation, pin exhaustion and recovery. Socket/TLS/ACL tests ran outside the restrictive sandbox. Next work: persistent authenticated sessions, repeated local timing baselines, variable activation traces, measured RSS, cost-aware placement and two isolated/physical hosts. VM testing remains pending because Hyper-V management privileges are unavailable.
