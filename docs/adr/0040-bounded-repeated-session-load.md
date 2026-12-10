# ADR0040: repeated authenticated load with bounded dispatch observations

Status: accepted for opt-in fixed-trace laboratory, 2026-10-25.

Two-client one-shot runs do not establish behavior under repeated admission and
release, mixed client pacing or persistent-connection rollover. Reuse the existing
verified two-prediction fixture, restarting each trajectory rather than pretending
to test longer-context generation. No additional model download is required.

Add explicit serve-load profiles only to development examples. The shared actor
admits3contexts under2MiB K/V, with4I/O workers,3queued tasks,256accepted sockets,
600second lifetime. Existing2second I/O,45second reply and5second idle limits
remain; the regular serve profile remains2contexts/1MiB/64accepted/180seconds.
The expert worker profile admits4096one-shot TLS connections or16persistent/QUIC
connections so bounded256request/60second connection retirement is expected.
It still dispatches sequentially per worker connection; there is no new wire
protocol, public discovery, unrestricted requester mode or admission bypass.

Instrument the optional control actor's backend dispatch with a stable anonymous
owner ordinal, sequence/command/outcome/position, authenticated queue wall and
backend wall. Reserve at most the accepted-socket budget of samples before any
worker starts. At most8owner ordinals exist. Replay, queue/owner Busy and failed
TLS do not enter the backend trace, retaining separate counters. This observer
is part of constructing the already opt-in session_rpc service; ordinary CLI
inference is unaffected. Its incremental overhead is not isolated in this trial.
It records no raw certificates, prompts, tensor values, addresses or filesystem
paths. Client/backend correlation uses explicit nonoverlapping test sequences.

The harness runs3clients for1..3two-step rounds; one deliberately delays1500ms
before each Next RPC. After they finish, another admitted client exits without
Cancel while a healthy client completes a fresh trajectory. Confirm idle cleanup,
then stop the owned expert worker and verify Fault releases a fresh context.
Record whether the worker was still running before stopping it: QUIC may already
have retired its idle connection/process. Do not call that an in-flight packet-loss
test. Existing controlled unit tests cover reply abandonment and queue saturation.

Sample combined working set and private commit with a nominal200ms polling sleep,
retaining actual relative timestamps/phase in CSV and5second load windows in
published JSON. Anonymized CSV copies contain only relative time, phase and
combined memory, without process IDs, addresses or paths. Sampling excludes continuous initialization coverage, can double
count shared resident pages and has unisolated observer overhead. K/V reservations
and lifecycle accounting are definitive within their payload scope; sampled RSS
trends cannot prove absence of leaks. Supervise only created child handles with
a540second polling deadline; synchronous kernels are not preempted by Rust I/O
or lease checks. Preserve all logs/identities, install nothing and create no cloud,
VM, driver, firewall or shared-host configuration changes.

Analyze nearest-rank percentiles and per-client completion with a standard-library
script. Client RPC minus queue/backend is an unattributed control residual,
including TLS/framing/scheduling/post-dispatch work, not pure wire latency.
Three equal completed trajectory counts are finite-run evidence, not a global
fairness/SLA proof. All clients use the same prompt; arbitrary/diverse prompts,
longer contexts and independent-machine capacity remain future gates.

Reproduction/evidence: [guide](../benchmarks/repeated-session-load.md), PERF-053.
