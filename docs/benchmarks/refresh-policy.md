# Refresh selection and budget experiment

The explicit `refresh_next` API selects a due routed lane under a profile-bound
window budget. Missing/expired precedes oldest fresh observations; one attempt
per target/window, including failures. See
[ADR0016](../adr/0016-refresh-selection-budget.md). No background work is added.

Reproduce on Windows PowerShell:

```powershell
$env:RUSTUP_TOOLCHAIN='stable'
$env:CARGO_INCREMENTAL='0'
./benchmarks/scheduler.ps1 -Refresh -RefreshPolicy -Trials 3
./benchmarks/summarize-refresh.ps1 -Path ./docs/benchmarks/refresh-policy-results.json
```

The CLI `bench-refresh ADDRESS --refresh-policy` uses the same TLS/cache/session
flags as the existing [explicit refresh benchmark](bounded-refresh.md).
This mode uses a 30s window, four attempts, 500ms admitted wall budget, 5s minimum
fresh age; the runtime still enforces the one-second interval. Rust callers can
construct their own bounded configuration. Each trial seeds only local costs,
selects one missing remote alternative, verifies that expert and verifies one
complete subsequent MoE inference. No iteration silently refreshes extra peers.

The report records policy attempts and charged elapsed time, whole refresh-call
time, inner refresh wall time, execution/RPC, preparation, full inference and
command/process boundaries. These are nested timers, not independent costs.
Candidate construction/selection is inside refresh-call time but before policy
admission; charging includes admitted execution and verification failures.
Accounting and timeout budgets are not preemptive CPU/RAM enforcement.

The experiment uses three fresh requester/provider process pairs per shape:
16 experts/top-k two/seed42, input/hidden 32/128,256/1024,1024/4096, reference f32,
no quantization. Persistent mutual TLS on loopback, bounded SSD/RAM caches.
Provider starts without the selected expert in application cache; local seed
timings can contain first cache loads, then reference inference warms them.
OS pages, power/thermal state and background load are uncontrolled. This is
correctness and extra-work accounting, not a matched no-policy speed comparison,
physical SSD-I/O measurement, physical LAN, load-change adaptation or a global quota.

## Executed result, 2026-10-23

Intel i7-1355U, RAM 34,029,125,632 bytes, Windows 10.0.26300, Rust 1.98.1,
Micron 2400A NVMe. Nine process pairs passed: nine expert outputs and nine full
MoE outputs matched reference, maximum absolute error zero. Each trial charged
one admitted attempt; all measured admitted times were below the default budget.
Per-shape medians over three trials, microseconds:

| Input/hidden | Whole policy refresh call | Admitted time charged | Inner expert refresh | Subsequent full inference |
| --- | ---: | ---: | ---: | ---: |
| 32/128 | 2420.6 | 2417.5 | 2413.5 | 32.1 |
| 256/1024 | 19031.6 | 19024.2 | 19018.2 | 720.0 |
| 1024/4096 | 64447.6 | 64434.7 | 64430.0 | 7159.5 |

Median per-sample difference between policy-call and inner-refresh timers is
8.6/13.4/17.9us. It includes profile/route validation, selection, admission,
charging and wrapper overhead, not only the selection algorithm. These are
nested costs already inside the first column. Providers each loaded one
application-cold expert without eviction. Full inference used zero remote
experts for small, one in one of three medium trials, one in all large trials.
The earlier direct-refresh measurements had different timing/state and target
choice; no latency improvement can be attributed to the new policy from this
uncontrolled comparison.

[Raw attempts](refresh-policy-results.json) retain failures if any;
the [single performance index](performance-index.md) records measured results
and development overhead. Logical-time tests exercise attempt/time exhaustion,
exact window/age boundaries and unsuccessful targets without sleeping through
30-second windows. The real-process harness exercises a single admitted attempt
per process, not window exhaustion or continuous refresh under changing load.
