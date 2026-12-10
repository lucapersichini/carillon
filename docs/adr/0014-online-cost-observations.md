# ADR 0014: bounded online costs, freshness and switching margins

Status: accepted for the opt-in adaptive API and benchmark. Default node/DHT
placement, protocol v2, certificate trust and discovery address policy are unchanged.

PERF-014 exposes drift between per-process calibration and later execution. Add
process-local observations keyed by model/layout/backend context, exact target
leaf and endpoint, transport/session domain, expert ID and local/remote lane. No shared reputation, credit
or verified-contribution claim is attached to timing. Profiles are never persisted
or silently reused after a model/target/endpoint change.

Transport domains are process-local identifiers, not wire identities or a stable
ABI. The default identifies the Rust transport type; persistent TCP explicitly
distinguishes TLS/plaintext. Custom transports must supply distinct domains for
different configuration modes whose estimates must not mix. Normal load changes
within a mode remain observations to learn, rather than new identities.

Retain at most 128 records, prune expired entries on insertion, and evict the
oldest deterministically at capacity. Observed samples are monotonic local wall
durations <=60 seconds. Update mean and absolute deviation with weight 1/4;
planning cost is mean plus deviation. This variability proxy is not a statistical
confidence bound. TTL defaults to ten seconds (configurable up to 300 seconds).
Completion and ingestion timestamps are separate: delayed ingestion must not make
old work fresh. Reject future, expired, duplicate/out-of-order samples. A strict
Instant comparison precedes duration arithmetic to cover sub-tick Windows cases.

Runtime records per-expert elapsed/completion times for scheduled execution.
After successful aggregation, a caller-provided verifier must accept the output
before observations and previous-plan state commit. Execution or verification
failure restores prior plan history and imports no partial lane work. No retry
or replay is introduced. Stale/invalid feedback after an otherwise accepted
inference is counted as rejected rather than turning that inference into failure.

Reprice the previous assignment with current costs on each decision. Keep it
unless the new predicted critical path improves by **more than** the maximum
of an absolute 50-us margin and 5% of the previous repriced critical path.
Eligibility loss overrides the margin immediately. Changed context or routed
expert order resets history. Explicit assignments are revalidated by the runtime
against current model/target, route IDs and availability before dispatch; a held
plan cannot bypass those checks.

Unknown/expired lane estimates become ineligible. No observation is synthesized
from the other lane, nor are unused peers probed implicitly. If no lane has a
fresh estimate for a routed expert, fail before dispatch and require explicit
recalibration. This can miss an improvement on an unused lane; bounded opt-in
exploration policy is later work; [ADR0015](0015-explicit-cost-refresh.md) adds
a separate caller-initiated refresh primitive. Queue estimates remain zero in the benchmark, and
global memory/admission/health/lease management is not replaced by this policy.

`bench-adaptive` shares an initial calibration with a frozen comparator, rotates
local/static/frozen/online strategies and verifies every result. Only the online
strategy's own selected jobs feed its estimator. Reference/baseline measurements
are not imported as free exploration. Calibration seeds retain the completion
time of the actual selected median observation, rather than the time the profile
is constructed. First-observed, physical SSD cold and application-cold state are
not interchangeable.

Evidence: [online measurements](../benchmarks/online-estimates.md). Forecast error
does not improve at every size. A retained large frozen outlier inflates mean
comparisons while medians remain close. Deterministic logical-time behavior is
tested separately from measured inference. Keep the feature opt-in until load,
hardware, expiry/exploration, admission and multi-provider behavior are validated.
