# Unified node lifecycle validation

Executed 2026-10-22 on Windows 10.0.26300, Intel i7-1355U, Rust 1.98.1 stable, debug build. Tests use small deterministic f32 synthetic models; process fixtures use sixteen experts, input 8 / hidden 16, top-k two and seed42. Socket/owner-ACL tests ran outside the restrictive sandbox with ordinary Windows user privileges. All fixtures track their own files and clean them without recursively deleting unrelated paths. No model checkpoint, Python runtime or new dependency was added.

```powershell
$env:RUSTUP_TOOLCHAIN='stable'
$env:CARGO_INCREMENTAL='0'
cargo fmt --all -- --check
cargo build --workspace --offline
cargo test --workspace --offline
cargo clippy --workspace --all-targets --offline -- -D warnings
# Focused reproduction:
cargo test -p mesh-peer service::tests --offline
cargo test -p mesh-peer --test node --offline -- --test-threads=1
```

All four workspace checks passed, with **119 unit/integration tests**, including six managed-service tests and seven unified-node process tests. The process tests independently establish:

- One provider process owns DHT and TLS serving; an independent requester discovers it through a bootstrap and executes both selected experts with output exactly equal to `ReferenceBackend`. Its catalog contains only the manifest, so neither selected expert can execute locally.
- Even/odd serving subsets match authenticated TLS metadata and DHT discovery. Unserved artifact lookups return no provider.
- Invalid trust, non-loopback bind, an occupied inference port, and missing/corrupt offered weights fail before `NODE_READY` or publication-progress output.
- A one-second idle serving lifetime closes cleanly, including manifest-only/no-offer mode. Restarting with the same stored key preserves the node ID.
- Reaching the accepted-connection limit terminates both services and closes the inference endpoint.
- Corrupting an offered expert after readiness causes inference to fail without result output and the node to stop with a nonzero `storage-error` result. The same storage failure on the very last allowed connection must still be reported as an error rather than clean connection-limit termination.

The six service tests cover identity/limit validation, idle and idempotent stop, malformed TLS followed by successful authenticated traffic, Drop/stop during a stalled TLS handshake, an authenticated client stalling before its request, and preservation of a seventy-millisecond absolute read deadline across polling slices. Stop tests assert completion below one second for these socket stalls. This does not bound shutdown during CPU execution, synchronous storage loads or arbitrary OS scheduling stalls.

An initial Windows test disproved the assumption that shutting down a cloned socket interrupts an already blocked read immediately: a thirty-second handshake timeout delayed stop. The successful implementation uses optional cancellation-aware 50-ms I/O polling for the managed service while retaining full-deadline behavior for existing transports. The final managed-service test run passed all six tests, including the original stalled-handshake case. Existing session/QUIC/TLS tests also passed in the full suite.

This increment validates lifecycle correctness and resource ownership. It does not benchmark throughput or claim a latency speedup. Existing release inference/discovery measurements remain in quic-comparison.md and discovery.md. Preflight deliberately reads each offered expert and clears decoded cache entries; startup/bytes-read counters include that work and OS page cache may be warm. Further benchmarks should separate startup integrity verification, first execution, warm cache, DHT traffic and resident working set, using repeated release trials and larger controlled shapes. VM/LAN/Internet, replica failover, concurrent dispatch and real-model results remain pending. Linux CI is checked through the PR.
