# Authenticated TLS loopback measurements

2026-10-21, Windows11/i7-1355U, Rust1.98.1, release f32. Same host metadata as environment.json. `benchmarks/tls-loopback.ps1 -Runs 10` generated two temporary owner-protected identities, authorized each peer's exact certificate and launched independent processes. Generated private keys were removed by the script; no credentials are stored in Git. Raw measurements: tls-loopback-results.json. Tests: validation-tls.log.

All ten runs used TLS1.3 mutual authentication, 16 experts/top-k2, input64/hidden256, seed42, one remote expert and one local expert. All outputs matched exactly (maximum absolute error zero).

| Component | Mean us | Min us | Max us |
|---|---:|---:|---:|
| Describe (including fresh TLS handshake) | 3336.38 | 2423.2 | 4042.5 |
| Mixed execution after advertisement | 6442.93 | 4140.0 | 9057.6 |
| Full mixed inference | 9790.41 | 7151.1 | 13108.8 |
| Local reference inference | 96.38 | 68.3 | 140.4 |

Every invocation opens a new connection; resumption/0-RTT are disabled. Ping is measured separately before inference. Full mixed inference includes routing, Describe and execution, with two fresh TLS handshakes. Peer initialization, key generation, weight generation/hashing and process startup are excluded. Handshake latency is not separately isolated. The provider executes sequentially and both peers retain all weights.

This small workload remains much slower remotely. These uncontrolled laptop samples have no confidence intervals and cannot isolate a TLS penalty by subtracting historical plaintext numbers collected at a different time. They establish a reproducible authenticated baseline, not useful LAN scaling. No two-physical-machine or Internet measurement has been performed.

Formatting, workspace build, 48 tests and Clippy -D warnings passed locally. Tests include mutual inference, missing/untrusted client certificates, untrusted server, renewed leaf using the same key rejected by exact pin, wrong SAN/expired server, forged advertised identity, plaintext rejection, stalled/trickling handshake deadlines, failure recovery, bounded identity files, key non-overwrite and independent processes swapping requester/provider roles. Windows key protection was exercised through System32 ACL utilities; Unix mode assertions run in Linux CI. Failure of ACL commands is handled before writing keys but not fault-injected by the suite.
