# Optional ETW in the Windows peer runtime

2026-10-24 Windows26300/i7-1355U/34,029,125,632bytes RAM/Rust1.98.1/release/f32.
No external server, VM or LAN involved. Client and provider are separate processes
on localhost, each pinned to affinity bit0/BelowNormal. This deliberately shared
CPU is not representative of independent machines. Frequency/thermal/cache/
background work uncontrolled; order rotates by trial, is not fully balanced.

Reproduce `./benchmarks/runtime-etw.ps1` and `./benchmarks/summarize-runtime-etw.ps1`.
[Raw attempts](runtime-etw-results.json), [initial summary](runtime-etw-summary-initial.json),
[final summary](runtime-etw-summary.json), [cleanup audit](runtime-etw-cleanup.json).
Both attempts base fa8bd2a plus working changes. Attempt0 precedes making the
registration guard's constructor private. Attempt1 repeats on final runtime code
and records raw Windows source SHA256 hashes and binary hashes. Account for line
ending normalization when checking source files. Do not pool the attempts.

Each attempt rotates six configurations across three trials:

|Name|Build|CLI|External collection|Text level|
|---|---|---|---|---|
|baseline|without feature|ordinary|none|INFO|
|feature-off|with feature|ordinary|none|INFO|
|registered|with feature|--etw, every1|none|WARN|
|active-1|with feature|--etw, every1|keywords3/level4|WARN|
|active-8|with feature|--etw, every8|keywords3/level4|WARN|
|active-16|with feature|--etw, default16|keywords3/level4|WARN|

The actual provider CLI uses16 synthetic experts,64input/256hidden, seed42,
reference CPU, in-memory weights, all experts, opt-in batches, one persistent
plaintext loopback TCP connection. Real expert-handler hooks emit events; no
benchmark-generated fake phase events. The client sends Describe, Ping,100Execute,
one two-expert batch, rejected-model Execute and invalid-dimension Execute.
It verifies102 expert outputs bit-for-bit against local reference and two exact
failure replies.105RPCs per process pair, no retries. Each run returns one
connection,105requests, zero transport failures, clean provider EOF/exit.

Per-attempt1836verified expert outputs,36errors,1890RPCs; across two attempts
3672outputs/72errors/3780RPCs.100valid single-expert RPC timings per configuration/
trial (300per configuration per attempt), include request encoding, transport,
server work, reply decoding and flush as implemented. Input clone/reference
construction and output verification are outside timers. First call is retained;
warmup/stable-state isolation is not claimed. Stdout rows are emitted at end.
Default server INFO is drained asynchronously through stderr pipes, **not** the
synchronous file logger from PERF-027. Registered/active configurations suppress
INFO. Their comparison with baseline includes this policy change; active versus
registered is the relevant enabled-collection control.

Mean valid Execute RPC microseconds across three equally sized trials:

|Mode|Attempt0|Attempt1 final|
|---|---:|---:|
|baseline|136.4540|115.8763|
|feature-off|138.7993|131.4977|
|registered|118.2157|117.9567|
|active-1|126.2617|101.4993|
|active-8|122.2367|103.0923|
|active-16|128.9287|108.6847|

All trial means/p50/p95/max are retained. Final feature-off mean exceeds baseline
by about13.5%; its trial means132.124/109.813/152.556us versus baseline121.128/
121.298/105.203us. Do not dismiss this regression or attribute it solely to the
one atomic check without isolating codegen/scheduling/host load. Final active-16
trial2 is117.467us versus registered104.938us; active-1 also regresses versus
registered in attempt0. Conversely some instrumented runs beat the controls:
that is not evidence ETW accelerates numerical inference. No significance,
outlier exclusion, universal overhead bound or end-to-end speedup is claimed.
Keep feature and CLI opt-in, not recommended as a general performance setting.

Per attempt active-1 produces105request+103expert events per capture; active-8
16+15; default active-16 10+9. Total393request and381expert events per attempt,
1548validated events across both. All schemas, statuses, sampling IDs and parent
TraceIds/ordinals verified. Rejected model has no expert phase; invalid dimension
has one unsuccessful phase when sampled at every1. Phase sums fit request duration.
No orphan/duplicate phases or extra process PID; EventsLost/BuffersLost zero in
all18captures. Counter stderr matches sampled request count and zero write errors.
Sampling counts include metadata/Ping, independently per operation.

Final active-1 matched Execute handler means19.460/18.715/19.801us versus RPC
100.306/99.368/104.824us; differences80.846/80.653/85.023us are **unattributed**,
not pure wire latency. Handler clock excludes sampling/metadata bookkeeping,
its final event write and all decoder/serializer/network work; expert clock
includes load/validation/compute but not its event write. Nested phase durations
must not be added to RPC time. No cross-host/per-hop, TLS/QUIC, cold SSD, real-MoE
or full Transformer claim follows. Shared Peer::handle hooks are transport-neutral;
active ETL capture was tested only on plaintext loopback here.

All owned sessions were stopped and independently queried absent. Copied provider
binaries removed; an additional initial pair of staging executables was removed
with checked absolute paths, bytes recorded in the cleanup audit. ETL/XML evidence
is retained under recorded target roots, not duplicated into Git. Controller uses
only the application GUID,64KB buffers2..8 and16MB circular cap, no system/kernel
providers or Windows policy changes. Tracerpt schema warnings retained: every own
provider record/field was verified, other ETL records not asserted decoded.

Harness walls37084.1309/43633.04ms (full precision in raw) include nested default/
feature builds12202.0059/13717.003ms and14372.8472/18971.1579ms respectively,
startup, probing, control/flush and decode. Do not add to RPC samples. Initial
preflight Cargo reported27.09/23.04s release builds outside these harnesses, no
standalone logs. Development Clippy failed on one test missing its new trace
argument (duration unmeasured); corrected. Validator initially omitted request105
because batch103 interrupts Execute request numbering: failed tool walls2.0022932/
1.8536716s, then corrected and all captures validated. These are development
costs, not runtime failures. No failed inference is hidden by those corrections.

Checks:228default workspace tests,229feature workspace tests, final native guard
library98tests; fmt/build/Clippy default and feature configurations. Windows CI
adds feature all-target check/Clippy and native library tests. Captures provide
real-process feature-path evidence beyond unit tests. Next retain this coarse
optional instrumentation, extend targeted queue/I/O/codec phases only as needed,
and continue Windows mapped-weight and real-model capacity validation.
