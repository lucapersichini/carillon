# First iteration validation

Local environment: Rust/Cargo 1.98.1, x86_64-pc-windows-msvc; installed stable override used. See validation.log for the final executed commands' output. The workflow repeats formatting, build, tests and Clippy on Linux. Check the GitHub run status separately; a configured workflow is not evidence of a successful run.

The suite covers analytic FFN output, top-k tie handling and stable softmax, weighted aggregation, fixed PRNG vectors, deterministic initialization, shape/finite validation, allocation overflow/budget rejection, every tested expert against matrixmultiply, CLI execution/errors, wire parsing/limits and two independent loopback processes. Network tests include stalled response deadline, disconnected peer, invalid expert, non-loopback rejection and mismatched request ID.

Memory accounting estimates one sequential reference/blocked inference; it does not enforce process RSS, concurrent call reservations or matrixmultiply internal workspace. The serving experiment is sequential and loopback-only. No LAN, SSD, GPU, quantized or real model test is claimed.

Model hashes and expert advertisements are implemented by protocol v2; see validation-v2.log and protocol-v2-results.md for the current 34-test suite. Next implementation tasks: validate authenticated transport before LAN; implement byte-budgeted SSD cache with pinned handles, integrity and single-flight loads; add calibrated critical-path scheduling and per-peer admission limits. Verify a quantized GGML FFN against the reference before any full model integration.

Authenticated transport is implemented in ADR0003; see authenticated-transport.md for explicit certificate pairing. Two-machine LAN validation remains pending. TLS validation and 48-test suite output are recorded in validation-tls.log and tls-results.md.
