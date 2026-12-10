# Gated reference validation

2026-10-24, Windows11 host, Intel Core i7-1355U, Rust1.98.1
(48a229cea2026-09-01), CPU f32, no pretrained checkpoint or quantization.
[Recorded outcomes](gated-reference-validation.json) contain test-harness times,
not kernel benchmarks. Performance/development costs: [PERF-031](performance-index.md#perf-031--gated-reference-correctness-and-development-costs-2026-10-24).

Executed successfully:

```
cargo fmt --all -- --check
cargo build --workspace --offline
cargo test --workspace --offline
cargo clippy --workspace --all-targets --offline -- -D warnings
cargo run -p mesh-engine --example gated-oracle --offline
```

Workspace tests: **232 passed, 0 failed**. New integration tests: **4 passed**,
including independently calculated f64 projections for three odd-shape inputs,
both router normalization policies, top-k/ties, bounded workspace, invalid
dimensions and nonfinite arithmetic. The standalone example independently checks
weighted aggregation; output0.92767054, f64 absolute difference2.655395880957201e-8.
CI now executes this example as well as the normal workspace suite.

The initial sandbox run failed existing socket/temporary-identity tests and left
multiple tests waiting over60seconds. Its exact owned process was terminated;
the full suite then passed outside the sandbox. The original log is retained in
ignored `.local-lab/gated-validation/workspace-test.log`, the successful log in
`workspace-test-unrestricted.log`. We did not rerun tests until successful without
changing an identified environmental condition. No product network change was
made to recover the run.

The project's named toolchain directory was incomplete. Commands used the
complete existing stable installation, reporting the identical pinned compiler
version, through process-local environment variables. No toolchain downloaded
or global settings modified. Cargo emitted incremental-cache hardlink-copy
warnings; isolated impact unmeasured. The Clippy command completed successfully.

No VM/server test was needed for these local primitives. No new model license
accepted, checkpoint downloaded, network service deployed or default altered.
This is preparation for M6, not verification against pretrained model outputs.
