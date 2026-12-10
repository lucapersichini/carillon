# Windows runtime telemetry

Build `cargo build --release -p mesh-peer --features windows-etw`. Leading global
options precede any command:

```
mesh-peer --etw serve 127.0.0.1:7777 1 all 42 --persistent --expert-batches
mesh-peer --etw --etw-sample-every 1 serve 127.0.0.1:7777 1 all 42 --persistent
```

`--etw-sample-every 1..1000000` defaults16, requires --etw; duplicate/invalid
options fail before command dispatch. Without the feature or on other platforms,
--etw returns an explicit unsupported error. Ordinary CLI execution is unchanged.
Library hosts use `telemetry::EtwGuard::start` under its documented unsafe module
lifetime contract, keep the guard alive through all handlers, then drop it.

External ETW controllers enable **MeshMoE.Runtime** GUID
`91e04e56-ee7a-4204-9724-442563e0a509`, informational level4, keyword1 for request
summaries,2 for expert phases,3 for both. This differs from the earlier benchmark
provider GUID. Use `benchmarks/runtime-etw.ps1` for managed, bounded captures and
cleanup. The CLI never creates logging sessions or modifies Windows policy.
Controllers may require additional host permissions. Captures matching this GUID
can include other explicitly enabled processes; our validator requires one PID.

|Event|Keyword|Fields|
|---|---|---|
|RequestCompleted|1|TraceId u64, RequestId u64, Operation u8, InputElements u64, ExpertCount u32, ElapsedUs f64, StatusCode u32|
|ExpertCompleted|2|TraceId u64, Ordinal u32, ElapsedUs f64, Success bool|

TraceId is unique per process across sampled requests, independent of remote
RequestId collisions. Correlate across processes with process identity, not TraceId
alone. Operation1=Execute,8=Batch,4=Ping,6=Describe,0=unexpected request. StatusCode
uses existing failure codes,0=success. Rejections before expert execution produce
no ExpertCompleted; a failed expert produces Success=false. Batch ordinals are
zero-based within the request; partial failure reports only attempted experts.
Malformed frames/authentication failures before Peer::handle produce warnings,
not fabricated request summaries. Panics/aborted processes need not emit completion.

Sampling is per operation while an enabled controller matches at least one
keyword; it is deterministic, not statistically unbiased. Clock starts after
sampling/metadata bookkeeping. Request duration contains validation, expert work,
batch accumulation and expert-event writes. It excludes decoder/serializer,
transport, queue before handler, sampling overhead and its own final event write.
Expert duration includes storage acquisition/loading and execution, not pure
kernel time. Durations are nested, not additive. Subtracting handler duration
from requester RPC leaves **unattributed** serialization/scheduling/socket/telemetry
work, not pure network latency. Only localhost TCP is measured in this increment.

With --etw the CLI retains warning/error text, suppresses all INFO text (including
DHT INFO not covered by these events). Default logging remains INFO. Stdout
protocol/CLI JSON stays unchanged. Shutdown stderr reports cumulative sampled
requests and ETW write errors; successful writes do not prove consumer delivery.
Validate captured event counts and EventsLost/BuffersLost separately. No raw
activation content is emitted, but numeric IDs, shapes and timing are sensitive
metadata. See [ADR0021](../adr/0021-opt-in-runtime-etw.md) and
[observed costs](../benchmarks/runtime-etw.md) before enabling on a real workload.
