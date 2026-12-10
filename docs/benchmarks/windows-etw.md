# Windows ETW evaluation

2026-10-24. Windows26300/i7-1355U/34,029,125,632bytes RAM/Rust1.98.1 release.
Single processor-affinity bit, BelowNormal; host workload, thermal/frequency and
cache state uncontrolled. This experiment prioritizes Windows; portable inference
and existing logging are unchanged. ETW is telemetry, not a faster compute/network
transport. The runtime does not yet route its production tracing events to ETW.

Use `./benchmarks/etw.ps1` and `./benchmarks/summarize-etw.ps1`. Requires Windows
and permissions to create the named ETW session, not necessarily an administrator:
this host token reported administrator=false and all sessions succeeded. Do not
change system logging policy to make it work. The harness records failed starts
instead of treating a disabled provider as an enabled measurement.

[Raw history](etw-results.json), [first summary](etw-summary-initial.json),
[file comparison](etw-summary.json), [cleanup audit](etw-cleanup.json).
Source base d49f2dd with these benchmark changes uncommitted. Separate release
example `mesh-peer --example etw-bench`, not a runtime option. Microsoft
`tracelogging1.2.4`/`tracelogging_macros1.2.3`, MIT, are target-Windows **development
dependencies only**. Source revision bdd914bd827ff6b9d6d65972d622834fdf04518a,
`etw/rust/tracelogging`; macros revision4d3c8b02da568d34daf977db7052a819ab4b18ec,
`etw/rust/tracelogging_macros`, plus Cargo.lock checksums. A static EXE provider and
unregister guard justify the single documented unsafe registration operation.

Provider `MeshMoE.Benchmark`, GUID f3b7288f-637b-4623-94a9-523cf7f8d3be,
level4/keyword1, event ExpertDone with synthetic RequestId and constant ElapsedUs23.
That23 is test payload, **not measured execution duration**. No prompts, tensor
values, peer identities or application requests are collected. No kernel/system
providers are enabled. Each unique session uses64KB buffers,2..8buffers,16MB
circular ETL, stopped in finally. Only owned names are queried/stopped.

Two attempts each alternate disabled/enabled order across three process pairs.
Each process has five trials and20samples per mode for emit-only and synthetic
inference-plus-emission (16experts/top2/input32/hidden128/seed42/reference f32).
One sample averages64calls; percentile statistics refer to group means, not
individual event tails. Eight warm calls precede each mode/trial. Provider
registration, subscriber construction, model/input generation and output are
outside timers. All rows are buffered. Model-owned-result drop is included.
Provider state is checked before/after. No background benchmark runs overlap.

Attempt0 compares no telemetry, ETW, tracing INFO filtered at ERROR, formatted
tracing to io::sink. Attempt1 adds the same formatted event written synchronously
to an owned file through Mutex<File>, no ANSI/target/timestamp. Cached file writes
are inside timers; one final sync_data is outside and separately reported.
ETW uses asynchronous kernel buffers: costs are not identical durability semantics.
No console, buffered async logger or existing stderr pipeline is benchmarked.
Attempt0 is retained; do not pool differing candidate sets/order.

Attempt1 mean emit-only microseconds/call, each mode100group samples per process:

|Pair|ETW disabled|ETW active|Format-to-sink in active process|Format-to-file in active process|
|---|---:|---:|---:|---:|
|0|0.00297|0.43191|0.38352|4.58220|
|1|0.00866|0.50016|0.42897|5.98606|
|2|0.00256|0.39705|0.35544|4.10973|

ETW disabled is near the2..3ns empty-loop baseline in most cases; do not interpret
tiny differences as precise overhead or negative cost. Active ETW is **slower than
format-to-sink** in all three pairs, but roughly10..12x lower emitter cost than
these synchronous text file writes. This does not prove superiority over a
properly buffered/asynchronous logger. File sync costs range1067.3..1867.2us and
are excluded from per-call figures. Each file has12880lines/577520bytes, validated.

With inference included, active-process means (none /ETW /format-file) are
9.79973/11.45880/14.85387us,11.62027/12.87281/18.80000us,
9.24642/9.78486/14.29283us. Workload results vary substantially, including
filtered/sink modes occasionally faster than none. Retain all outliers and trial
means. These measurements support a Windows diagnostic candidate, not a promised
model latency improvement. No network, SSD loading, scheduling or real LLM tested.

Every active run reports12880successful writes; warm events included. ETL decodes
contain exactly12880provider events, all with valid names/fields/ranges and
EventsLost=BuffersLost=0. Across both attempts:77280verified events. `tracerpt`
warns that some trace events do not match schema; warning retained, our provider's
complete fields verified independently in its XML output. Do not suppress that
warning or claim all other ETL records decoded. Get-WinEvent reading the ETL was
denied by this token; tracerpt succeeded. Session cleanup audit confirms all six
owned sessions absent. Local ETL/XML evidence remains under recorded target roots;
hashes, sizes, summaries and timings are committed, not bulk traces.

Harness walls8286.3922/12271.0757ms include nested build1655.996/4073.8264ms,
process execution, session control, flush and decoding; not additive to event
cost. Decoder/validator CPU is outside benchmark processes and not timed separately.
Dependency fetch8.6862276s tool wall is setup; earlier incorrect `cargo fetch
--locked` failed in3.2074363s before updating the new lock entries. Get-WinEvent
denial tool wall2.2211974s includes preceding XML read; no isolated denial time.
All are development/diagnostic costs, not per-request delays.

Decision: keep the benchmark and Windows compile/Clippy CI, then implement an
**opt-in** provider for coarse request/phase summaries, correlated numeric IDs,
sampling/level/keyword gates and bounded collections. No per-element logging or
unconditional capture. Compare against actual stderr and a buffered logger before
changing defaults. Kernel CPU scheduling/I/O tracing is a separate opt-in future
diagnostic experiment. Windows optimization remains the immediate focus.

Sources: [Microsoft ETW overview](https://learn.microsoft.com/en-us/windows/win32/etw/about-event-tracing),
[TraceLogging event metadata and tradeoffs](https://learn.microsoft.com/en-us/windows/win32/tracelogging/trace-logging-about),
[Microsoft TraceLogging Rust source](https://github.com/microsoft/tracelogging/tree/bdd914bd827ff6b9d6d65972d622834fdf04518a/etw/rust/tracelogging).
These document the mechanism; performance claims above come only from this run.
