# ADR 0013: opt-in measured-cost scheduling over two serial lanes

Status: accepted for the synthetic experimental API and benchmark. Existing
`node`, `dht-infer`, `run-distributed` and replica-selection defaults retain
their placement policy; the numerical dispatch helper is shared.

PERF-013 demonstrates that remote overhead depends strongly on expert size and
that remote execution need not beat local execution. Add a dependency-free
`mesh-scheduler` crate accepting per-expert eligible local/remote duration
estimates and one queue delay per lane. Storage location and compute placement
remain separate. `None` excludes a lane when weights/resources/policy do not
permit it; eligibility is a caller assertion, not verified contribution.

Each lane is sequential; the two lanes may overlap. Enumerate at most 2^16
assignments and minimize the maximum lane finish time, charging queue delay
once for a used lane. Empty lanes finish at zero. Deterministic ties prefer
fewer remote experts and then the lowest route-index mask. This exact small
planner provides an oracle for future bounded heuristics. It is not a general
multi-peer optimizer. The separately measured 16-task cost is material; retain
the cap and consider caching/heuristics before enlarging it (PERF-015).

The opt-in Peer API validates target identity/model, costs against actual routed
expert order, and advertised remote availability before dispatch. For a mixed
plan it runs one scoped remote worker and the caller's local lane concurrently;
single-lane plans avoid a worker. Collect results in original routing order for
deterministic weighted aggregation. Always join the worker. Propagate execution
errors without trying the failed expert elsewhere. A cancellation flag prevents
additional lane work once a failure is observed, but already committed work may
continue until its deadline; no distributed rollback is promised.

The scheduled execution phase has one absolute deadline checked before/after
each expert. Remote calls receive the remaining budget. Planning is bounded
separately and precedes that phase. Synchronous CPU/storage operations cannot be
preempted; caller return may wait for those operations and worker cleanup.
There is no global admission queue, cancellation RPC or hard process-RSS limit.
Existing per-cache payload budgets and integrity checking remain authoritative.
Buffering routed outputs adds bounded memory beyond those payload counters.

`bench-schedule` is explicitly authenticated. It calibrates the selected experts
on a fixed input, retaining four observations and using the median of the three
after the first. Local estimates cover acquisition and kernel execution; remote
estimates cover a complete expert RPC. Do not add RTT/transfer again to that RPC
estimate. Both lane queue estimates are explicitly zero in this dedicated
benchmark. The crate also exposes checked RTT/transfer/load/compute composition
for future independently measured components; it does not collect them itself.

Calibration costs are frozen per benchmark process, not refreshed online. The
three compared strategies rotate order: all local, existing sequential remote
preference, and planned execution. Each full output is checked against the local
reference. Calibration/metadata cost is outside per-sample execution and reported
separately. The benchmark needs local weights; the runtime API can exclude local
execution and a cache test covers a manifest-only requester.

Evidence and limitations: [scheduler measurements](../benchmarks/scheduler.md).
Small/medium jobs choose local but incur scheduling overhead; one of three large
trials chooses a split. Forecast error, calibration amortization and same-host
variation prevent a general parallel speedup claim. LAN, heterogeneous nodes,
live queue/resource telemetry, confidence margins, estimate expiry/refresh,
replication and multiple remote lanes are follow-up work. DHT binding-lease
validation must remain part of any later discovery/scheduler integration.
