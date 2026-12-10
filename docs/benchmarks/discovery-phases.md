# DHT lookup phase attribution

This experiment instruments PERF-002 in the [single performance
index](performance-index.md). It does not change discovery timeouts, query
parallelism, provider admission or certificate trust. Timing is diagnostic, not
proof that stopping a query earlier would retain sufficient live replicas.

```powershell
$env:RUSTUP_TOOLCHAIN='stable'
$env:CARGO_INCREMENTAL='0'
./benchmarks/discovery-phases.ps1 -Iterations 5
```

The release harness follows the previous replica topology: bootstrap A,
independent unified providers B/C, and a fresh manifest-only requester E per
command. Providers hold sixteen identical synthetic experts, input8/hidden16,
top-k2, seed42, reference Rust f32, no quantization, 1 MiB decoded cache budget.
All discovery is loopback TCP/Noise; inference uses one-shot mutual TLS with
explicit preference B then C. Provider/root TTL is 120 seconds. Five live calls
precede killing B and five failover calls; finally both providers are killed.
Every successful inference is checked against local reference execution. OS
page cache, scheduling, thermal state and unrelated background load are not
controlled; the trial is fixed-order and small.

Successful lookup JSON includes `lookup_phases`:

- `setup_us`: discovery-node construction/listener readiness/bootstrap admission
  and argument validation within the original lookup boundary. Key/catalog loading
  and requester runtime construction remain outside it.
- `providers_us`: the complete provider-search API call, including lookup closure
  and query cleanup. The node's `first_provider_us` starts when the admitted query
  begins awaiting events. `provider_tail_us` is the remaining query interval after
  the first nonempty provider event. Both are nested diagnostic intervals, not
  extra phases to add to `providers_us`.
- `bindings_us`: sequential descriptor retrieval and verification for candidates;
  `binding_attempts` contains at most four durations and success flags, in attempt
  order. These attempt durations are included in `bindings_us`.
- `shutdown_us`: requester runtime shutdown. The outer `lookup_us` also includes
  small intervening bookkeeping/JSON construction; it is not full CLI wall time.

Provider request/success/failure/pending counters are Kademlia query snapshots,
not bytes, unique hosts, transport RTTs or verified contributions. A completed
query can retain pending requests. `provider_terminal_event` and `provider_cap`
distinguish terminal progress from the existing four-provider cap; they do not
prove every possible replica was found. Empty results have null first/tail
timings. A failed admitted query retains an error snapshot; an invalid admission
resets that snapshot without starting a query.

Repeated inference rows reuse descriptors and emit `lookup_phases:null` after
the first row, avoiding duplicate phase charges. Successful discovery diagnostics
are also logged on stderr before numerical selection, so a later TLS/execution
failure does not erase the lookup evidence. Failed provider queries log their
snapshot and elapsed lookup time on stderr. Neither path logs activations or
private keys. The final all-unavailable command preserves its diagnostic stderr
in the report alongside full-command wall time and exit status.

Raw results, hardware metadata, source parent/dirty status, measured binary and
Cargo.lock SHA-256 belong in `discovery-phases-loopback.json`. Total RSS, physical
disk traffic and network bytes remain unmeasured. The committing feature revision
contains the exact instrumented sources; source HEAD during the experiment is
the parent because the measurement itself is committed with the changes.

## Results

Measured 2026-10-22 22:33 UTC (2026-10-23 Europe/Rome), Intel i7-1355U,
34,029,125,632 bytes RAM, Windows 10.0.26300, Rust 1.98.1. Raw evidence:
[discovery-phases-loopback.json](discovery-phases-loopback.json).

| Median of five calls | Both providers live | B stopped |
|---|---:|---:|
| Complete lookup boundary | 24.1557 ms | 2056.9803 ms |
| Setup | 6.1589 ms | 7.2752 ms |
| Provider-search API | 12.6655 ms | 2041.3857 ms |
| First nonempty provider event | 5.7077 ms | 8.6676 ms |
| Query interval after first provider event | 6.8504 ms | 2031.8597 ms |
| Both descriptor lookups together | 3.9294 ms | 2.6338 ms |
| Runtime shutdown | 0.9157 ms | 0.4325 ms |
| Requests / successes / failures, every call | 3 / 3 / 0 | 3 / 2 / 1 |
| Numerical error, every call | 0 | 0 |

All ten inferences succeeded against the exact local reference, with two remote
experts each. Both descriptors were retrieved successfully in every call. All
provider queries reached a terminal event, with no pending requests and without
hitting the four-provider cap. Rows are independent medians; do not sum them to
manufacture an end-to-end median. First/tail intervals are nested inside the
provider-search API timer.

The outage delay is concentrated after an early nonempty provider response,
inside provider search; descriptor retrieval and runtime shutdown do not explain
the two-second interval in this workload. The same queries record one failed
Kademlia request. These observations do not isolate that request's TCP connect,
Noise handshake, scheduling or transport-specific timeout components, and the
aggregate counters do not identify which peer supplied each response. There is
no basis here to attribute the delay to serialization, model computation or SSD
loading.

When both providers stop, the full command fails with exit2/no output in
**6168.4579 ms**. Its preserved stderr reports initial lookup 2074.7984 ms,
first provider hint at 6.8724 ms, provider search 2056.9275 ms with three requests,
one success and two failures, and successful retrieval of two stale descriptors.
The later failed metadata probes take 2013.4598 and 2011.5236 ms. This exposes
the sequential discovery-then-probe costs; a signed descriptor/hint does not
establish live capacity. This is one failure sample, not a general deadline
guarantee or an improvement over historical measurements.

Engineering decision: retain the complete-query default for this increment.
Next prototype incremental candidate delivery and authenticated metadata
validation while discovery is still running, with an explicit cancellation/
partial-coverage policy once a compatible trusted provider is available. Do not
blindly terminate at the first unverified hint or globally shorten timeouts.
Tests must include early stale/untrusted hints followed by a later healthy
replica, no providers, all unavailable, descriptor expiry and cancellation
cleanup. Measure coverage, false failures and latency against this same full-query
baseline before changing the default. This investigation supplies the needed
attribution; it does not yet reduce the measured DHT latency.

Validation passed on Windows: formatting, workspace build, **145**
unit/integration tests and Clippy with warnings denied. The new deterministic
query-deadline test verifies failure statistics, pending-query cleanup and reset
of stale diagnostics; the independent-process replica test checks query-counter
accounting and null diagnostics on reused batch rows. The harness checks phase
boundaries, counter sums and successful descriptor attempts in all measured
success cases. Linux CI results are tracked through the PR.
