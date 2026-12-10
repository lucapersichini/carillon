# Development and maintenance

Mesh-MoE remains experimental. Repository organization and automated
checks support maintainability; they do not imply production readiness, a stable
API, independently audited security or a published release.

## Changes and review

Start focused branches from `main`, preserve descriptive commits and open pull
requests. `CONTRIBUTING.md` defines the minimum checks; `CODEOWNERS` identifies the
maintainer. A maintainer-owned project cannot provide independent human review by
having the author approve their own change. State actual validation and review
separately. Update `CHANGELOG.md` for user-visible changes, ADRs for architectural
decisions, and the existing optional-feature/performance indexes when applicable.

`main` should require pull requests, the successful `check`, `windows-etw` and `windows-lab-evidence` checks, block force pushes and
deletion, and include administrators. Until those protections are configured on the hosting side they are development
conventions, not server-enforced rules.

## CI and dependencies

The pinned Rust toolchain is in `rust-toolchain.toml`; application dependencies use
the committed `Cargo.lock`. CI actions are pinned to full upstream commit IDs.
Review upstream changes before updating pins. GitHub-hosted runner images still
change over time; recorded OS/toolchain/backend details remain necessary for
performance comparisons. No CI timing establishes inference performance.

CI runs on PRs and pushes to `main`, with manual dispatch available. Feature-branch
pushes are covered by their PR rather than a second identical push run. A new
revision cancels the superseded run in the same PR/ref concurrency group. Jobs
have a 15-minute ceiling and read-only repository permissions. CI parses laboratory
scripts and validates saved evidence; it does not provision guests or run driver
experiments. An action pin is a reproducibility control, not a security audit.

## Known test caveats

The Rust workspace's tests pass on Windows on a machine that is not loaded. Tests that use real network timers (in `udp_link` and
`udp_exchange`) can fail when the machine is busy and pass when run alone. On Linux one test,
`the_integer_stack_approximates_the_model_and_a_ring_computes_the_same_approximation`, fails and has not been investigated.

## Publishing and recovery

Keep credentials, model weights, raw identifying logs and recovery bundles in ignored local storage. Audit every file before publishing a
repository copy; never use an unrestricted mirror push from an unreviewed source.

This repository was created on 2026-12-09 as one snapshot of the maintained development branch. Earlier commits, review discussions and the
older repositories were not imported: commit and run links in historical reports (for example in the performance index) point at those
repositories and do not resolve here. Source and numerical evidence were retained. Never merge a clone of an older repository into this one.

See [metadata policy](benchmarks/metadata-privacy.md) and the single
[performance index](benchmarks/performance-index.md) for maintenance measurements.

