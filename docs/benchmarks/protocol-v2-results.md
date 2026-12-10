# Protocol v2 validation and measurements

Captured 2026-10-21 on the environment recorded in environment.json (Windows11, i7-1355U, Rust1.98.1, release f32). Commands: `cargo fmt --all -- --check`, `cargo build --workspace --offline`, `cargo test --workspace --offline`, `cargo clippy --workspace --all-targets --offline -- -D warnings`. All passed locally: 34 tests. See validation-v2.log for test output. Loopback tests require socket permission; a sandbox-restricted run was interrupted after connection failures. Retrying with loopback permission passed. Local incremental caching was disabled after the sandbox prevented hardlinks; this is not a source-code warning.

`benchmarks/loopback.ps1 -Runs 10` recorded loopback-v2-results.json, preserving the initial loopback-results.json. Ten separate compare processes used one sequential server, all 16 experts offered, top-k2, input64/hidden256, seed42. Every comparison executed one expert remotely and one locally; all maximum absolute output errors were zero.

| Component | Mean us | Min us | Max us |
|---|---:|---:|---:|
| Describe/advertisement | 1946.82 | 819.4 | 2662.4 |
| Mixed execution after advertisement | 3713.42 | 2058.5 | 5440.2 |
| Full mixed inference | 5665.07 | 2880.9 | 8095.1 |
| In-memory Execute encode/decode | 4.2553 | 2.2785 | 6.3547 |

Serialization averages 1000 encode/decode iterations per compare. Full inference includes routing, Describe and mixed execution; the first health ping is outside it. Peer initialization, generation/hashing of weights and process startup are excluded from these component timings. Neither peer saves weight memory yet.

These are unisolated laptop measurements, not confidence intervals or an optimized-network result. v2 adds an extra TCP connection for Describe; comparing total latency with v1 is not an equivalent-work experiment. The metadata phase has measurable cost. Retain these baselines when evaluating persistent connections and announcement caching. CPU utilization, power limits and warm/cold conditions were not controlled. No LAN or throughput scaling claim is made.

New correctness coverage includes content-hash stability, changes in router/all FFN tensors/top-k, memory-budget independence, model rejection before Execute, explicit provider-side subset/model/peer checks, empty/even/odd advertisements, concurrent unique request IDs and wrap rejection, malformed advertisement lengths/order, old-version rejection and independent-process inspect/mismatched-model tests.
