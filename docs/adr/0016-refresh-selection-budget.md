# ADR0016: explicit refresh selection and wall admission budget

Status: accepted for experiments, 2026-10-23.

## Decision

Add a process-local, model/target/endpoint/transport-profile-bound refresh policy
to the scheduler crate. It chooses from at most 32 eligible routed lane/expert
candidates. Missing or expired observations come first, then descending fresh
age. Ties use ascending expert ID, then local before remote. Fresh observations
younger than a configurable minimum age are excluded.

Use a fixed window with an attempt limit and a cumulative admitted-operation
wall-time budget. One target can be attempted only once per window, including
failed attempts. A single outstanding admission must finish before another can
be made. Its deadline is at most the remaining wall budget or 60 seconds.
Completion charges actual elapsed time, on success or failure. Overruns remain
visible and consume the remaining budget. Invalid configurations, contexts,
duplicate/oversized candidate sets and backwards clock values are rejected
before mutating admission state. Empty candidates are valid and do no work.

Defaults: 30-second window, four attempts, 500ms cumulative wall budget, minimum
fresh observation age five seconds. Construction accepts bounded explicit values:
window 1..300s, attempts 1..32, wall budget >0 and <=window, age <=300s. Fixed
windows reset on the first admission check at/after the boundary when no job is
outstanding. Usage reports the current accounted window; it does not advance time
or reset itself when read. There is no timer task.

`AdaptiveState::refresh_next` is a caller-driven tick. It revalidates profile,
model and target, derives current routes/advertised remote eligibility and ages,
honors the existing one-second per-state interval, then asks the policy to admit
one target. A skipped tick returns None without invoking the verifier or network.
Verification receives the selected expert ID, lane and output, so a caller can
validate the actual target rather than assuming route order. An admitted failure
propagates after its elapsed time is charged. Normal inference does not call it.

The existing direct `refresh` API remains available. The policy is not a hard
CPU/memory quota: callers can create another state/policy or bypass this API;
CPU kernels, storage and verification are not preemptible. An operation can
overrun its deadline/budget, but late output cannot commit a cost estimate.
Charging covers admission-to-finish (including execution/verification failures),
not all earlier candidate construction. No verified contribution is established.
Policies do not predict useful speedup or know global queues/reliability.

## Evidence and limitations

`bench-refresh --refresh-policy` explicitly enables the default policy, seeds
local observations only, selects a missing remote alternative, validates it and
then validates full adaptive inference. `refresh_call_us` contains policy
selection, admission, refresh and charging; `refresh_wall_us` is the nested
single-expert operation. `policy_charged_us` is also nested, not an extra phase.
The previous direct benchmark remains available and its old results retained.

Logical-time tests cover selection, age/window boundaries, no repeated failed
targets, attempt/time exhaustion, overruns, pending guards and context/clock
validation. Runtime tests verify failure charging, interval skipping, unavailable
peers and target-aware verification. Independent-process tests exercise both
direct and policy modes over mTLS. [Measured costs](../benchmarks/refresh-policy.md)
do not establish an adaptive latency benefit under changing loads or physical LAN.

Live queue/admission telemetry, global resource accounting, multiple remote
providers and workload-benefit-driven exploration remain separate work. A
budget window longer than observation TTL can deliberately leave some lanes
expired; this policy does not guarantee continuous availability or fairness
under changing routes. Tune the explicit budget to the application workload.
