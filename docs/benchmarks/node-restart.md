# Provider crash and endpoint migration

On 2026-10-23, five fresh debug test processes passed an independent-process
restart experiment. Production `mesh-peer` commands run a surviving DHT root,
provider and fresh requester commands on loopback. No discovery or TLS actor is
mocked. The provider is forcibly killed and waited for, then restarted using the
same identity directory and weight store. The old inference port is held by a
test listener so that the new port must differ.

The test asserts:

- The original endpoint is discoverable before the crash and `inspect` fails
  after process death.
- Persistent node key, certificate and private key remain byte-identical; both
  advertised node ID and TLS ID remain unchanged.
- Fresh queries through the surviving root obtain the new signed endpoint.
  Queries have a two-second budget; retries are bounded by eight attempts and a
  fifteen-second admission deadline. An active attempt may finish after that
  deadline. Publication-progress output alone is not treated as discovery proof.
- A subsequent fresh `dht-infer` executes two remote experts and matches the
  deterministic local Rust reference exactly.
- Children are killed/waited through fixture ownership; only known fixture files
  and empty fixture directories are removed.

## Executed results

[Raw attempts and logs](node-restart-results.json) retain all five process exits,
watchdog state, per-case timings and host/toolchain metadata. All five runs used
one successful rediscovery query, with zero failed rediscovery queries and no
watchdog expiry. Validation wall time total was **30,351.8219 ms**.

| Observation (ms) | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: |
| Crash through rejected inspect | 2150.53 | 2167.23 | 2195.05 |
| Restart through observed new endpoint | 2361.74 | 2399.41 | 2563.91 |
| Restart through correct inference | 2551.18 | 2648.62 | 2803.85 |

The host was an Intel Core i7-1355U with 34,029,125,632 bytes of installed RAM,
Windows 10.0.26300, Rust 1.98.1. Workload: 16 experts, top-k 2, input 8, hidden 16,
seed 42, Rust reference backend, f32 without quantization. Node cache/router
budgets use CLI defaults of 16 MiB each. These are debug lifecycle observations,
not release inference performance results. Storage type, physical SSD latency,
RSS and network bytes were not measured.

Crash rejection includes kill/wait, CLI startup and its bounded inspect timeout.
Rediscovery includes restart/startup, waiting for publication progress, and the
fresh lookup. Recovery includes that entire rediscovery interval plus the next
inference command. **Do not sum these nested intervals.** The roughly two-second
waits are retained evidence; this experiment does not isolate their internal
cause or demonstrate an optimization.

A separate unit test uses real mutual TLS Describe, then deterministically sets
the prepared lease to the current expiry boundary. Execute returns
`PermissionDenied`, with exactly one Describe connection and no execution. This
tests the commit-time lease guard; it does not simulate DHT TTL propagation or a
clock jump. Existing monotonic health-cache tests separately cover the exact
ten-second cooldown boundary and isolation by endpoint, certificate, model and
expert.

## Reproduction and limits

From the repository root in PowerShell, with Rust 1.98.1:

```powershell
$env:RUSTUP_TOOLCHAIN='stable'
$env:CARGO_INCREMENTAL='0'
./benchmarks/node-restart.ps1 -Iterations 5
cargo test -p mesh-peer --lib lease_expiring_after_prepare --offline
```

The harness compiles once, then runs the test executable in five fresh processes,
with a 60-second process watchdog. Failed attempts retain stdout/stderr and do
not become successful samples. JSON records the source parent and dirty flag
because the implementation was measured before its final feature commit.

This validates one provider restart while the root survives. Requesters are fresh
CLI processes: retained batch claims do not refresh, and this is not evidence of
automatic recovery in a long-running inference session or health-cache process.
It does not prove stale records disappear immediately, provider TTL expiry,
recovery after root loss, arbitrary churn, same-endpoint recovery, simultaneous
restarts, or VM/LAN/WAN behavior. No execution replay is introduced.

Windows validation on this change: `cargo fmt --all -- --check`,
`cargo build --workspace --offline`, `cargo test --workspace --offline`
(160 passed), and `cargo clippy --workspace --all-targets --offline -- -D warnings`
all passed. Linux CI is recorded with the pull request rather than inferred from
these Windows results.
