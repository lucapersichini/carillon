# Five-identity loopback provider discovery

Measured 2026-10-22 on Intel i7-1355U, approximately 32 GiB RAM, Windows 10.0.26300, Rust 1.98.1, release build. Source and dependency checksums are recorded by the feature commit and Cargo.lock. Raw results: [discovery-loopback.json](discovery-loopback.json).

```powershell
$env:RUSTUP_TOOLCHAIN='stable'
$env:CARGO_INCREMENTAL='0'
./benchmarks/discovery.ps1 -Iterations 10
```

Four long-running independent discovery processes form `D -> B -> A <- C`, and each fresh requester E bootstraps only C. D publishes all sixteen expert artifacts and its signed TLS endpoint. A separate inference process uses D's TLS credentials and trusts E's certificate. E has a manifest-only store and explicitly trusts D's public certificate. Kademlia can learn direct routes: this bootstrap topology does not force all subsequent packets through A/B/C. Discovery uses libp2p0.57.1, Kademlia0.49.0 and TCP/Noise/Yamux; inference uses existing protocol-v2 mutual TLS, without persistent sessions. This experiment does not compare discovery TCP with QUIC.

The synthetic model has input 8, hidden 16, sixteen experts, top-k two, seed42, reference Rust f32, no quantization. Provider TTL is sixty seconds, requester configuration ten seconds. Stores and test-only identities stay under ignored target/; the report contains no private keys. The physical storage inventory is recorded, but OS page cache, thermal state and unrelated background activity remain uncontrolled. The final report was captured after the workspace test run completed.

| Measurement | Observed |
|---|---:|
| Successful independent lookup commands | 10 / 10 |
| Lookup p50 | 24.5444 ms |
| Lookup p95 (nearest rank; maximum of ten samples) | 38.9543 ms |
| Successful discovered inferences | 3 / 3 |
| Discovery portion of those inferences | 23.0175 / 39.5741 / 19.3011 ms |
| Execution portion of those inferences | 12.1468 / 14.7970 / 13.7195 ms |
| Remote experts per inference | 2 |
| Maximum absolute error versus local reference | 0 |
| Command failure after stopping provider discovery and inference processes | 4191.7632 ms, exit 2, no result output |

Ten samples do not establish a stable tail distribution. Lookup timing begins after creating the requester runtime and loading its key/catalog and includes listener setup, queries, descriptor verification and runtime shutdown. Execution timing excludes the separate preliminary authenticated metadata probe; it is not complete CLI wall time. Inference timing also includes a subsequent metadata exchange and fresh TLS expert calls. The initial inference has empty application weight caches, later ones reuse the provider cache; this does not imply physically cold SSD reads. No numerical speedup is claimed for this deliberately tiny workload.

Stopping the provider leaves potentially live announcements elsewhere. The requester must check the TLS endpoint and fail without replaying expert execution when it is unavailable. The observed failure duration includes discovery and bounded probing; it is not a general failover guarantee. Expiry and capacity reclamation are independently unit-tested without wall-clock sleeps. Live-provider replication, alternate-provider recovery and large churn are not measured here. Control traffic, total RSS and network bytes remain explicitly null/unmeasured in the report.

Windows validation executed all four required checks: fmt, workspace build, 106 unit/integration tests, and Clippy with warnings denied. Seventeen new discovery unit tests cover strict signatures/encoding, stable keys, TTL, invalid records, provider-key admission, cumulative peer/address limits and Kademlia routing-address pruning. Two process tests cover five identities with intermediaries, manifest-only remote execution, wrong TLS trust, disconnection and corrupt-key handling. Socket/ACL tests require permissions outside the restrictive sandbox; ordinary Windows user privileges suffice. Linux CI is verified through the pull request.

An initial process test failed because seventeen simultaneous publication queries could exhaust the original sixteen-stream Yamux limit; waiting a long TTL before retry also delayed bootstrap recovery. The implementation now budgets 256 transport streams for bounded discovery queries and retries initial publications promptly. Subsequent full tests and the recorded benchmark passed without that error. A first benchmark run overlapped validation and its failure timer included later metadata collection; it is superseded by the final JSON with the timer stopped immediately after command termination. No failed experiment is presented as a successful measurement.

Next: combine discovery/inference lifecycles, publish only actual serving state, test replicated providers and restart/churn, measure traffic/RSS and lookup tails over longer runs, and validate isolated VMs and two physical hosts. Public DHT, NAT, relays, contribution verification, distributed scheduling and real-model inference remain outside this result.
