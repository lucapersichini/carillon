# Replica health cooldown: matched batch experiment

The experiment compares `dht-infer --health-cache off` and `on` with identical
five-request batches after the preferred provider has stopped. Measured
2026-10-22 22:17 UTC (2026-10-23 in Europe/Rome), Intel i7-1355U,
34,029,125,632 bytes RAM, Windows 10.0.26300, Rust 1.98.1 release.
Raw results: [replica-health-loopback.json](replica-health-loopback.json).

Run from the repository root on Windows with the recorded stable Rust toolchain:

```powershell
powershell -ExecutionPolicy Bypass -File benchmarks/replica-health.ps1 -Iterations 5
```

The script builds the release workspace offline, creates fresh owner-protected
identities, and starts bootstrap A plus unified providers B/C. Both providers hold
the same deterministic reference-f32 synthetic model: 16 experts, top-k 2, input
width 8, hidden width 16, seed 42, and a 1 MiB decoded expert cache. Requester E has
only the manifest and explicitly trusts B before C. All traffic uses loopback;
discovery uses TCP/Noise and inference uses one-shot mutual TLS.

After confirming both signed claims are discoverable, the script stops B. A
request trusting only C warms C's selected weights before either measured batch.
It then runs one health-off batch followed by one health-on batch in separate
requester processes. Each batch performs its own DHT lookup exactly once and
reuses those verified claims for its subsequent requests. Claim leases remain
subject to validation. The report never compares these batches with the older
fresh-process-per-request benchmark to attribute an effect to claim reuse.

Every output must match local reference inference within absolute error 1e-6.
With health off, every request must attempt two metadata probes: unavailable B
then live C. With health on, the first request does the same, while subsequent
requests within the ten-second cooldown skip B and probe C once. The script fails
if these counts differ, including if the cooldown expires during the batch.
Inference execution is never retried after activations are sent.

`probe_us` measures authenticated metadata probe time only. `selection_us` includes
candidate filtering and probe selection. `inference_us` includes selection and
execution; `lookup_us` records discovery separately and is zero on subsequent
requests, which also set `lookup_reused=true`. Compare repeated requests within
each batch separately from its first request: the first request initializes
requester health and includes discovery. Batch wall time also includes process
startup and teardown.

The generated `replica-health-loopback.json` records every request, numerical
errors, source HEAD and dirty status, CPU, RAM, storage inventory, OS, Rust,
topology, workload, TTLs, mode order, and the paths to raw JSONL retained under
ignored `target/`. RSS and traffic bytes are explicitly unmeasured. One ordered
batch per mode provides a behavior check and exploratory timings, with no
confidence intervals or general speedup claim. OS page cache and scheduling are
uncontrolled; this experiment does not establish LAN performance, scaling, real
model throughput, or benefit from adding peers.

## Executed result

| Boundary | Health off | Health on |
|---|---:|---:|
| First request DHT lookup | 2055.5904 ms | 2058.7423 ms |
| First post-DHT inference, including selection | 2043.0503 ms | 2079.0373 ms |
| Subsequent inference median (four requests) | 2068.9591 ms | 46.6779 ms |
| Subsequent inference mean | 2068.3127 ms | 46.6615 ms |
| Subsequent inference maximum | 2081.2479 ms | 47.3243 ms |
| Subsequent actual Describe time median | 2026.0043 ms | 13.6367 ms |
| Full five-request command wall time | 12420.3594 ms | 4380.5241 ms |
| Failed probes per request | 1 / 1 / 1 / 1 / 1 | 1 / 0 / 0 / 0 / 0 |
| Cooldown skips per request | 0 / 0 / 0 / 0 / 0 | 0 / 1 / 1 / 1 / 1 |
| Reference-matching outputs | 5/5, maximum error 0 | 5/5, maximum error 0 |

The observed batch saves 8039.8353 ms and suppresses four failed probes. This
is a matched exploratory observation in a single fixed off-then-on trial, not a
general speedup estimate or confidence interval. Both modes reuse descriptors,
so the difference cannot be credited to DHT caching. The first failed TLS probe
and the approximately two-second initial DHT lookup remain in both modes. See
PERF-001 and PERF-002 in the [single index](performance-index.md).

Health is process-local and does not survive a fresh command. Readmission at
exact cooldown expiry, key isolation, success removal, capacity eviction and
security-filter ordering have deterministic tests; live restart recovery and
false-suppression rates remain unmeasured. No background recovery probe runs
during cooldown. A recovered preferred node can wait up to ten seconds, and
all cooling candidates produce an explicit failure. The finite batch stops if
its signed descriptors expire; it does not silently extend their leases.

Validation: `cargo fmt --all -- --check`, workspace build, all **144**
unit/integration tests and Clippy with warnings denied passed on Windows. The
new coverage includes six health policy tests and a batch-argument test; the
existing replica process test now validates three requests after a provider is
killed. No execution replay remains covered by the corrupted-weight process
test. A read-only second-agent review found no blocking issue. Linux CI is
reported separately through the pull request.

The initial test attempt was not executed because automatic approval review
was unavailable at the usage limit; the resumed complete test run passed. No
failed or unexecuted test is included in the passing count. Initial Cargo lock
contention and interrupted sandbox builds are tracked as development overhead
in the index, not inference measurements.
