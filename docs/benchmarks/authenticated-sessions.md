# Authenticated bounded session-control prototype

This opt-in laboratory connects the shared decoder pool to two independent
authenticated control clients. The actual full-depth CPU OLMoE model remains
inside one shared coordinator by default. The optional
[remote expert extension](shared-remote-experts.md) adds pinned worker dispatch
without changing this control protocol. Arbitrary prompts remain unsupported. It executes the existing fixed two-prediction trace only.
Ordinary CLI, expert RPC v2, discovery and public participation remain unchanged.

```powershell
cargo build -p mesh-peer --example session-service --features model-generation --release --locked
cargo build -p mesh-peer --bin mesh-peer --release --locked
./benchmarks/session-service.ps1 -Source .local-lab/olmoe-generation-20261025 -Output .local-lab/session-service-trial
```

Requires existing verified PERF-048 fixtures, Windows/PowerShell7 and release
binaries. No download, Python, GPU, VM, driver, firewall or cloud changes. The
harness creates fresh private certificate directories/start-stop markers under
a new ignored output directory and only starts/stops its own hidden children.
Omit the example/feature to disable. Library `mesh_peer::session_rpc` is behind
`real-model`; constructing it is explicit and starts no listener by default.
The model example requires `model-generation`, implying native tokenizer support.

Raw development syntax (the harness supplies all paths/addresses):
`session-service serve ROOT IDENTITY TRUST_A TRUST_B TRUST_C ADDRESS STOP_FILE`;
`session-service check IDENTITY TRUST_SERVER ADDRESS START_MARKER`;
`session-service capacity|abandon|probe|untrusted IDENTITY TRUST_SERVER ADDRESS`.
Stop/start markers are local operator configuration, never peer-supplied paths.

## Trust, framing and admission

The separate TLS1.3 ALPN is `mesh-moe/session/1`, not expert ALPN `mesh-moe/2`.
Both ends validate certificates and exact leaf pins. Trust is explicit, up to
eight leaves. Parent TLS settings disable0-RTT/resumption/tickets. Bind is restricted
to loopback in this laboratory. This does not implement LAN discovery/trust.

Protocol magic/version `[M,S,0,1]`, fixed17-byte request and21-byte reply; one
request per connection. No arbitrary strings, prompt, tensor, path or code arrives
over this interface. Trailing data cannot execute another command. Commands are
Open,Next(expected_position),Cancel,Status. Replies carry a typed status,
position and optional token ID. Request IDs must strictly increase for each
authenticated identity's accepted backend requests during this service lifetime.
Replay rejection does not advance K/V or refresh the remaining idle allowance.
Time spent waiting in the authenticated queue is excluded from idle time;
requests arriving after expiry cannot revive a context. Sequences are not
durable across server restart. Status can inspect position/last token after an
uncertain delivery; no request is automatically retried. This is not an
exactly-once response-delivery guarantee.

Each pinned identity has at most one in-flight RPC. The real adapter admits one
context per identity, at most two contexts and1MiB aggregate persistent K/V.
Both contexts borrow one dense stack/head and one840MiB decoded expert cache.
Pool IDs never cross the wire; the authenticated certificate selects the context.
Library backend implementations own model quotas and must honor their outcome
contract. A denied third session does not allocate a decoder context.

Paused contexts retain their budget but cannot block ready work. Resume joins
the pool's ready tail; the actor pauses the context after each requested token.
Bounded FIFO dispatch plus one pending RPC per identity prevents a new request
from jumping an already queued request. This is ready-request ordering, not
equal wall-time service or parallel kernels. Unrequested next tokens are not
computed. Idle chat histories/readiness beyond this policy remain future work.

The example allows4active handshake/I/O workers,2queued tasks,64total accepted
connections,2-second handshake/header/write timeout,45-second reply wait,
5-second idle lease and180-second service lifetime. Generic API bounds are
1..8workers/queue slots,1..256accepted connections,nonzero I/O/reply/idle limits
up to60seconds and at most600seconds lifetime. Metadata tracks at most8trusted
owners. Full queues/duplicate in-flight identities reply Busy without model work.
There is no unbounded pending-admission queue.

Idle time starts after backend completion. An authenticated queued/in-flight
request prevents idle expiry; otherwise a slow token for another user could
incorrectly expire a waiting session. Cancel releases K/V explicitly. A client
that exits without Cancel is reclaimed by its lease, not immediately on normal
per-request TCP close. A reply timeout marks work abandoned; synchronous kernel/
load callbacks cannot be interrupted, and cleanup occurs after they return.
Lost writes also mark abandonment. Stop joins bounded I/O workers and cancels
remaining contexts; it cannot preempt a nonreturning backend callback. Caller
must implement external process supervision for that case. These limits do not
provide adversarial DoS resistance or global OS CPU/RAM quotas.

## Verified behavior and timing

The harness opens two identities before a start marker, rejects a third and an
untrusted certificate, then checks both two-step predictions, repeated request
IDs, stale positions, status and explicit cancellation. Another admitted client
exits without Cancel; after a six-second idle wait its status must be NotOpen.
Graceful stop must report zero contexts/K/V and four numerically verified token
events. Every real logit/hidden value and routed expert inventory retains the
previous independent oracle criteria. No tolerance was widened.

Seven RPC unit tests cover malformed/truncated/version/request-ID frames, trusted
owner isolation, session cap, replay/stale position, wrong ALPN/untrusted client,
idle expiry, duplicate in-flight Busy, timed-out callback cleanup and full queue.
A new pool test covers pause/resume, preserved budget and ready-tail ordering.
An explicit-clock regression covers queue-wait exclusion without refreshing a
replayed request's remaining allowance, and rejects late-arrival revival.
Existing error/rollback tests remain. Actual timeout/preemption tests use a
controlled fake backend; the real model trial does not intentionally exceed45s.

Client elapsed time includes TLS setup, queue, CPU/model preparation, control
round trips and cancellation. Maximum queue wait starts after authentication/
decode and ends before serial backend dispatch; it is not pure network latency.
Model preparation and expert compute are nested token phases, not additive to
token wall.100ms sampled combined Windows working set covers the active-client/
idle test phase, not exact lifetime peak or enforced RSS. The local shared-session
control is adjacent but not a randomized matched transport benchmark.

TLS protects the connection; the trusted model operator sees the workload and
outputs. Certificates, identities, paths, endpoints, logs and activation arrays
remain ignored. Published evidence contains only generic Windows metadata and
numerical aggregates. Results/failures are indexed as **PERF-050** in
[the single index](performance-index.md); see [sanitized evidence](authenticated-session-results/).

The recorded Windows trial passes four verified predictions (201,216logits and
8,192hidden values), two replay rejections, two stale-position rejections,
explicit cancellations, one capacity denial, one untrusted TLS rejection and one
idle expiry. Final context/K/V counters are zero.20connections are accepted,
17backend requests processed,2replays handled before backend dispatch and1TLS
failure. Actual queue-full/timeout tests are controlled unit cases; real-trial
Busy/abandoned counters are zero.

Generation window40,563.2835ms; client walls40,473.3083/40,478.456ms. Sampled
combined working set2,431,848,448bytes. Token walls10,143.8003 /10,136.8555 /
10,021.2823 /10,126.616ms; nested provider preparation7938.911 /7653.3705 /
7576.8964 /7737.7689ms and compute1519.8686 /1717.9247 /1687.4825 /1638.8122ms.
Maximum authenticated queue wait10,139.1875ms overlaps other tokens' work.
The adjacent local shared-session control also takes40,477.5677ms work. Boundaries
and order differ: do not subtract these values to infer pure network overhead or
claim a transport speedup. Host/page-cache/thermal conditions remain uncontrolled.
The six-second idle wait is deliberate correctness-test time,6055.2014ms observed.

An earlier successful smoke trial has39,385.5514ms generation and2,432,479,232bytes
sampled resident footprint. Its legacy idle counter includes probe/shutdown as
well as the wait; the final harness captures the wait before those operations.
Initial endpoint tests fail on Windows because accepted sockets inherit the
nonblocking listener mode. Explicit blocking mode on each accepted socket fixes
the channel; TLS close-notify is also sent before normal close. No host network
setting changes. Failed compile/test observations are retained in PERF-050.

An additional lease review first reproduced false expiry after an on-time request
waited behind another token. The final policy excludes actual queue wait from
idle accounting without refreshing the remaining allowance; late requests still
expire. A deterministic-clock regression and105optional peer tests pass. The
lease remains5seconds. The final corrected service rerun passes all four tokens
and negative checks:39,980.5624ms generation,2,432,372,736sampled resident bytes,
10,349.981ms max authenticated queue wait and6016.1847ms deliberate idle wait.
Context/K/V counters finish at zero. The failed review run remains recorded;
its wall was not measured separately.
