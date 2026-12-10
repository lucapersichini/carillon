# Shared weights and bounded token-round-robin sessions

`mesh_model::SessionPool` borrows one `DecoderStack` for up to64active ready
sessions, each with independent K/V. The owner supplies a shared output head and
expert provider. No tensor/kernel changes, threads, unsafe code or dependencies.
This is a library API; normal CLI and peer dispatch remain unchanged.

Admission rejects before allocating K/V if the session count or aggregate
persistent K/V payload would exceed the configured limit. IDs do not reuse
removed slots. `PoolError` distinguishes full, missing, wrong-turn, invalid-chunk
and cache-budget rejections. `remove` explicitly completes/cancels a session and
releases its cache reservation. This budget excludes dense/provider weights,
allocator/parser overhead, inputs, outputs, scratch and queue metadata; it is not
an OS RAM limit or a reservation of physical pages.

Only the head of `ready_order` may append one token. Every returned attempt,
including provider/head/workspace/context errors, moves that session to the tail;
its K/V commits only after downstream completion succeeds. Invalid IDs, turns
or multi-row chunks consume no turn. New sessions join the tail. There is no
automatic retry or unbounded pending-admission queue. The caller must provide
ready work for admitted sessions or pause/remove unavailable/completed sessions.
The later `admit_paused`, `pause` and `resume` APIs retain the same K/V budget;
paused contexts are excluded from ready ordering and resume joins the tail.
Existing `admit` still starts ready. See the [control-service follow-up](authenticated-sessions.md).
This pool manages active generation, not idle chat histories.

The fairness contract is **one token attempt per ready session per round**.
Token costs differ, synchronous kernels/I/O cannot be preempted, and callback
panic/nonreturn is outside returned-error handling. There is no wall-time fairness,
network/user identity, CPU quota, deadline, asynchronous readiness or public
service admission. Mutable ownership permits one execution at a time. A future
server must enforce identity/resource admission and propagate network deadlines;
this API does not repair sequential persistent/QUIC servers automatically.

## Reproduce the matched local experiment

Use the existing verified [two-step fixture](autoregressive-model.md). No new
download, Python, VM, driver, network or cloud is required for these runs.

```powershell
cargo build -p mesh-model --example shared-sessions --features text-tokenizer --release --locked
./benchmarks/shared-sessions.ps1 -Source .local-lab/olmoe-generation-20261025 -Output .local-lab/shared-session-trial -Trials 2
```

The example requires explicit `ORACLE_DIRECTORY shared|isolated USERS(1|2)`.
Both modes use the same serial token ordering and fresh process/cache; `shared`
loads one stack/head/tokenizer/provider, `isolated` loads one of each per user.
Each user feeds its own first native prediction into its second step. All logits,
final hidden values, routes, greedy IDs/decoding and K/V positions are verified
against the independent complete-prefix oracle. Criteria remain unchanged from
PERF-048. Returned numerical errors are inside the K/V completion gate. Completed
users are removed and final aggregate K/V reservation must be zero.

PowerShell7 harness starts one hidden child at a time, samples its working set
every100ms, preserves stdout/stderr and terminates only that child on a180-second
trial deadline. Output must be a new directory under ignored `.local-lab`.
`-Trials 1..4` defaults2pairs, alternating isolated/shared then shared/isolated;
one-user shared baselines bracket the pairs. Both modes deliberately retain the
same serial algorithm; this isolates sharing from a changed scheduling policy.
It does not reproduce the competing-process/network experiment in PERF-048.

Explicit payload limits:2GiB dense per model instance,840MiB/35-entry decoded
expert cache per instance,16MiB per-step stack workspace,4MiB head workspace and
1MiB aggregate K/V per pool. Shared two-user admission uses the whole1MiB K/V
budget. Tokenizers/source snapshots retain prior bounds. The oracle/input
embeddings/report structures add small separately unbudgeted allocations.

`initialization_ms` includes all instance loads, provider/pooled K/V admission
and input preparation. `work_ms` includes the complete serial work window;
per-token wall includes reference verification. `queue_wait_ms` is time from
admission/previous turn completion until its next turn, including coordinator
bookkeeping; it is not a transport/OS queue measurement. Provider preparation and
expert compute are nested inside per-token walls. No intentional fault passes
are included in these timing trials; unit tests cover returned-error rotation.
Process wall includes startup/init/work/report/shutdown.100ms sampled working-set
peaks are observations, not exact peaks or enforced RSS caps.

The fixed prompt/two users exercise identical demand; no varied real-user trace,
long context or heterogeneous hardware is established. Shared provider cache
metrics/timing may reflect other sessions' weight access; K/V and activations are
not shared. Raw activations/text/paths remain ignored. Omit the example/feature
and do not construct `SessionPool` to disable; no background behavior is enabled.

Measurements and failures are indexed as **PERF-049** in
[the single index](performance-index.md), with [sanitized evidence](shared-session-results/).
No speedup claim follows from payload reduction alone; report both time and RAM.

## Observed Windows results

Six fresh-process runs complete with ten user trajectories/twenty predictions:
all1,006,080logits,40,960hidden values, route inventories, greedy806/2181IDs and
positions match the existing independent oracle. No numerical criteria changed.
Two-user shared turns are exactly user0,user1,user0,user1; separate synthetic
tests cover distinct sequences, later arrivals, errors/cancellation and budgets.

| Case (executed order) | Init ms | Work ms | Sampled peak working set bytes |
|---|---:|---:|---:|
| Shared, one user before |1521.6817|9142.3780|2413936640|
| Isolated, two users,0 |3143.1684|19701.3934|4804456448|
| Shared, two users,0 |1776.3867|18975.3798|2414215168|
| Shared, two users,1 |1667.9260|19469.1324|2413744128|
| Isolated, two users,1 |3468.5230|25078.2394|4804366336|
| Shared, one user after |1691.3874|14732.8514|2413207552|

Shared two-user dense admission accounting1,494,761,472bytes versus2,989,522,944isolated
(the inherited estimate includes one8KiB input row per instance);
decoded expert cache budget840MiB versus1680MiB. The shared pool tracks1,048,576total
K/V bytes for two users (same aggregate across isolated pools), released to zero.
All caches have zero hits; this trace still thrashes35-entry expert caches.
The observed working-set reduction is about half, and the payload reduction is
explicit. This is one process with shared/duplicated components, not a comparison
with the simultaneous remote clients of PERF-048 or an enforced OS memory cap.

Latency is variable: singleton work changes9.142to14.733seconds between bracketing
runs; isolated second trial includes an8.533-second token. Neither background
load, thermal state nor storage/page-cache effects were controlled or attributed.
Retain this variation instead of claiming a causal latency speedup. Observed wait
equals preceding serial work plus bookkeeping, not an independent network queue.
More samples under controlled conditions are required for a latency conclusion.
