# ADR 0021: optional Windows runtime ETW

Status: accepted, opt-in at build and runtime; no performance guarantee.

The standalone ETW experiment showed lower emitter cost than synchronous text
files, not universally faster inference. Add `windows-etw` as an optional native
dependency/feature of mesh-peer, with explicit leading `--etw` CLI consent and
an external controller selecting events. Default builds have no normal dependency
on TraceLogging; unsupported builds reject the flag instead of silently ignoring it.

The shared `Peer::handle` path emits RequestCompleted; each admitted individual
expert call emits ExpertCompleted with a parent process-local monotonic TraceId
and batch ordinal. Numerical/storage/protocol APIs and replies are unchanged.
Request duration excludes decoding, encoding, transport and its own event write;
expert duration includes input validation, acquisition/loading and computation,
excludes its event write. No complete end-to-end or pure wire timing is implied.

Default sampling is every16 eligible requests **per operation**, selecting the
first and then everyNth. Separate streams prevent a repeated Ping/Describe/
Execute sequence from always sampling Ping. Controllers gate keywords1=request,
2=expert, level4. No controller/registration means no clocks or sampling counters;
feature-off stub has no tracing work. Process sequence/counters do not reset on
re-registration. ETW write errors are counted, never change inference replies.

CLI --etw suppresses INFO text, retains WARN/ERROR, and reports sampled requests/
write errors once at shutdown. This avoids duplicate per-expert text; DHT INFO
records are also suppressed and are not translated to this provider. Stdout JSON
is unchanged. ETW is not a generic tracing-subscriber bridge. Existing library
consumers configure their own text subscriber; the CLI policy is explicit.

Provider registration uses a nonconstructible, noncloneable guard and one
process-wide owner gate. Its unsafe public start contract requires unregistration
before DLL unload; CLI is a static EXE, drops the guard before process::exit,
including command failures. Native tests cover invalid intervals, duplicates and
re-registration. In-flight traces require guard lifetime per that contract.

Only counts, operation, opaque numeric correlation IDs, status and durations are
emitted. No tensors, prompt strings, paths, expert/peer identities or addresses.
Timing/shape metadata can still reveal workload; opt-in ETW is not prompt privacy.
CLI does not start a controller, session, background capture or system provider.

[Two-process Windows trials](../benchmarks/runtime-etw.md) validate output and
error equivalence, event schemas, parent phases, sampling and cleanup. Timing
results include regressions and uncontrolled host variation: keep opt-in and do
not infer a speedup from the earlier standalone logger benchmark. Fine-grained
codec/queue/OS/transport phases, real-model and physical-LAN timing remain future work.
