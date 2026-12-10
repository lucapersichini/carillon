# First cost-aware scheduler experiment

## Implemented and measured

The runtime now has an opt-in two-lane scheduler. One lane executes locally and
one uses a single selected remote provider; both can overlap, with experts
sequential inside each lane. Assignment minimizes the predicted critical path,
not the sum of expert costs. A unit counterexample (two jobs costing 8 ms locally
or 10 ms remotely) selects a split finishing at predicted 10 ms instead of
all-local 16 ms, even though the split has more summed work. These are illustrative
test estimates, not hardware benchmark numbers.

[ADR0013](../adr/0013-two-lane-cost-scheduler.md),
[runtime API](../../apps/mesh-peer/src/scheduled.rs),
[planner](../../crates/mesh-scheduler/src/lib.rs),
[benchmark harness](../../benchmarks/scheduler.ps1),
[raw attempts](scheduler-results.json),
[summary script](../../benchmarks/summarize-scheduler.ps1).
This is not yet online adaptation or the default DHT scheduler.

## Method

Executed on 2026-10-23: Intel Core i7-1355U, RAM 34,029,125,632 bytes,
Windows 10.0.26300, Rust 1.98.1, Micron 2400A NVMe SSD. Release reference Rust
f32, no quantization, sixteen experts/top-k two, seed42. Same-host loopback,
one persistent mutually authenticated TCP connection per fresh trial. No public
enrollment or network-policy changes. Three fresh server/requester process
pairs per size, twenty iterations per pair, sixty samples per strategy/size.

The command authenticates Describe once. For each routed expert it measures
four local executions and four remote RPCs, keeping all observations but using
the median after discarding the first. A separate local inference provides the
comparison oracle. All three strategies then rotate execution order per
iteration: local, static remote preference, scheduled. Twenty is not a multiple
of three, so position counts differ by one within each process; raw order is
retained. Model/input and estimates remain fixed for the process lifetime.
Queue estimates are zero, not measured shared queue lengths.

`local_us` covers full local inference. `static_remote_us` covers the existing
sequential remote preference with already selected metadata. `scheduled_us`
covers routing, planning, dispatch, joining and aggregation. `planning_us`
includes routing/eligibility assembly and exact assignment; the separate
planner-only benchmark below excludes routing. `scheduled_execution_us` covers
dispatch through aggregation after planning. Do not sum nested timers.
All strategies reuse the same authenticated metadata; no DHT search or new
Describe is charged per sample. Initial authentication remains in calibration.

Both executing caches hold the two selected experts (1/5/65 MiB by size). Each
loaded exactly two experts with zero evictions. Application caches are warmed
by calibration; OS pages, laptop power/thermal state and background load are
uncontrolled. Cache accounting is expert payload, not RSS. Source parent/dirty
state and measured binary/lock hashes are recorded before the final commit.

## Results

Pooled means in milliseconds; sixty correlated samples within three process
trials. **All 540 complete inference outputs passed the 1e-6 reference tolerance**;
no failed runtime attempt occurred. Per-expert calibration outputs also passed.

| Input / hidden | All local | Static remote | Scheduled | Remote experts chosen |
| --- | ---: | ---: | ---: | --- |
| 32 / 128 | 0.01076 | 0.50485 | 0.01652 | 0 in all 60 |
| 256 / 1024 | 0.72847 | 1.66405 | 0.76900 | 0 in all 60 |
| 1024 / 4096 | 11.34384 | 17.55802 | 9.83819 | 0 in 40, 1 in 20 |

The scheduler avoids unhelpful remote calls on small/medium jobs, while its own
routing/planning/collection overhead makes it slower than direct local inference
there. For large jobs, the split occurs in only the second process trial:

| Large trial | Local mean ms | Static mean ms | Scheduled mean ms | Scheduled placement |
| --- | ---: | ---: | ---: | --- |
| 0 | 9.93033 | 16.01723 | 9.56664 | all local |
| 1 | 12.27556 | 21.18243 | 9.13481 | one local, one remote |
| 2 | 11.82565 | 15.47439 | 10.81311 | all local |

The pooled scheduled mean is lower in this run, but most plans are local and
even all-local implementations vary. Do not attribute that entire difference
to parallelism or extrapolate a stable LAN speedup. Shared CPU/cache bandwidth,
inter-call pacing and host state were not isolated. These values are not a
matched rerun of PERF-013's earlier calibration-free experiment.

Forecasts are imperfect: mean absolute error between predicted critical path
and measured scheduled execution is **5.10 us / 168.55 us / 2032.94 us** for
ascending sizes. Large trial1 predicted 7.8733 ms and measured mean total
scheduled latency 9.13481 ms. Remote calibration costs can substantially exceed
later RPC costs. The experiment does not identify the cause of this drift.
Online observations, bounded estimate age and confidence margins are necessary
before broader adaptive placement claims.

Mean calibration duration was **21.12 / 49.29 / 501.73 ms** by size, including
metadata, expert samples and the local oracle. The per-iteration comparison
excludes this startup cost. A short session may not amortize calibration even
when its scheduled iterations are faster. No whole-session speedup is claimed.

Release build wall time was **15,995.3748 ms**; summed child-command wall time
was **10,401.2981 ms**, including identities, weight preparation, calibration and
iterations. Server startup/cleanup/reporting are not fully included in that sum.
Known generated weights and credentials totaling **571,373,325 bytes** were
removed nonrecursively; raw metrics and small ignored logs remain.

## Planner-only cost and bound

The dependency-free planner enumerates at most 2^16 assignments and rejects
empty/duplicate/oversized task lists, unavailable tasks and overflowing costs.
Queue delay is charged once on a used lane; ties favor fewer remote experts.
Checked cost-component composition rounds transfer duration upward and rejects
zero bandwidth or overflow. It is separate from the measured full-RPC estimator.

[Planner raw samples](scheduler-planner-cost.json) retain twenty release calls
after one warmup with illustrative fixed costs and no network. Mean time:

| Tasks | Planner mean us |
| --- | ---: |
| 2 | 0.19 |
| 8 | 5.23 |
| 16 | 4941.73 |

The sixteen-task cost is material. The cap prevents unbounded search but is not
a latency guarantee. Use this exact implementation as a bounded oracle; evaluate
cached plans or a bounded heuristic before extending task counts or selecting
it for very cheap high-top-k workloads. It is not a multi-peer scheduling solver.

## Reproduce and next work

```powershell
$env:RUSTUP_TOOLCHAIN='stable'
$env:CARGO_INCREMENTAL='0'
./benchmarks/scheduler.ps1 -Iterations 20 -Trials 3
./benchmarks/summarize-scheduler.ps1
cargo run --release -p mesh-scheduler --example planner-cost --offline -- 20
```

With an explicitly paired service already running, `mesh-peer bench-schedule
ADDRESS --persistent --tls-cert LOCAL.der --tls-key KEY.der --trust-cert
REMOTE.der --iterations 20` performs the same calibrated comparison, emitting
one `schedule-calibration` JSON record then `bench-schedule` JSONL rows. Both
ends must use the same persistent setting. Add the existing cache flags for
larger models. The benchmark needs the selected local weights; the library
API can instead exclude local execution when unavailable.

Tests cover all-local/all-remote/split output ordering, exact reference output,
metadata/cost/availability rejection before dispatch, two lanes starting before
either finishes, joining, failure propagation without replay and late result
rejection. A real loopback cache test uses a manifest-only requester with no
weight reads and a provider cache holding one expert; two remote experts execute
correctly with one eviction. Storage limits remain active. Eligibility is not a
global memory reservation or proof of contributed resources.

Scheduled execution uses an absolute phase deadline; planning precedes it and
synchronous CPU/SSD work is not preemptible. Another lane can already have
committed work when cancellation is observed; it is joined, not replayed.
Existing default inference/discovery policies remain unchanged. Next: actual
LAN/hardware measurements, live queue and cache-load observations, estimate
refresh/expiry, plan caching/heuristics, resource admission and several remote
lanes. No verified twenty-PC or real-model inference is claimed.

Windows validation: formatting, workspace build, all **175 tests**, and Clippy
with warnings denied passed. The release benchmark and planner example were
actually executed. Linux CI is reported through the associated pull request.
