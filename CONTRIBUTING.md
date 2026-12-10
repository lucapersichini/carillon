# Contributing

Mesh-MoE is an experimental Rust runtime. See [current status](docs/roadmap.md),
[architecture](docs/architecture/overview.md) and [optional features](docs/optional-features.md)
before proposing a change. Contributions are welcome under the conventions below.

Use the pinned stable toolchain in `rust-toolchain.toml`. Create a focused feature
branch from `main`, make descriptive commits, and submit a pull request explaining
the problem, resulting behavior, validation and limitations. Keep unrelated work
separate. Follow `AGENTS.md` when using development agents. Do not rewrite shared
history during ordinary development.

Run these checks before requesting review:

```text
cargo fmt --all -- --check
cargo build --workspace --locked
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
```

CI additionally exercises real-model feature builds, Windows ETW and saved Windows
evidence. Use focused tests for affected feature combinations. Optional heavyweight
experiments are not prerequisites for ordinary contributions; document exactly
which checks were executed and which were not. Do not provision VMs, install
drivers or contact external peers through a normal CI run.

Numerical and protocol changes need independent correctness checks and explicit
resource bounds. Do not claim faster inference without reproducible measurements.
Record measured costs, including failed experiments, in the existing
[performance index](docs/benchmarks/performance-index.md). Separate payload limits
from process RSS and virtual-network results from physical LAN results.

Never commit credentials, private keys, model weights, personal paths or internal
infrastructure metadata. Review raw logs and JSON before publishing them; see
[metadata policy](docs/benchmarks/metadata-privacy.md). Review model and dependency
licenses before adding downloads or redistributing components. Contributions use
the repository's MIT license; third-party materials retain their own terms.

For suspected vulnerabilities follow [SECURITY.md](SECURITY.md). For reproducible
bugs or proposals use the issue templates, with anonymized inputs and environment.

