# ADR 0012: opt-in incremental discovery with metadata overlap

Status: accepted for experimental synthetic loopback inference; full search
remains the default.

PERF-002 shows a provider hint arriving in milliseconds followed by a roughly
two-second provider-query tail during an outage. Waiting for search completion
before authenticating candidates serializes these costs. Add an explicit
`dht-infer --discovery-mode early` comparison mode, retaining `full` unchanged
as the default and reference policy.

Discovery admits one incremental provider query per node. Every swarm event is
captured centrally, including events observed while descriptor lookup or normal
driving is in progress. Retain at most four distinct identities and four queued
arrivals over the complete query lifetime, not four on every drain. Preserve
terminal errors and query snapshots; explicit finish cancels outstanding work
and releases admission. Buffered hints precede a retained terminal error for
incremental consumers. The complete-query wrapper still propagates terminal
errors even after receiving hints, preserving its previous semantics.

The early orchestrator retrieves signed descriptors for arrived candidates and
runs metadata-only preparation on one blocking worker, while polling discovery
in bounded ten-millisecond slices. This serial worker bounds CPU/thread/socket
admission and keeps existing per-probe and overall deadlines. It may overlap a
dead preferred endpoint's probe with the remaining DHT query. It does not race
unbounded probes or detach workers: every worker is awaited, including after
deadline or an event-driving error.

Preparation checks explicit TLS trust, literal loopback endpoint, descriptor
expiry, authenticated model fingerprint/dimensions and first routed expert. It
sends Describe only. Untrusted/incompatible/unavailable candidates do not stop
the search; later queued candidates can be prepared. Discovery may stop after
one prepared compatible trusted candidate. A query failure does not invalidate
an already authenticated usable candidate; diagnostics preserve that failure.
This is deliberately partial coverage, not proof of optimal placement.

Certificate order ranks the currently available preparation batch. A preferred
certificate whose claim has not arrived does not block a prepared lower-priority
provider. Thus early and full may choose different replicas with identical
weights; early is not a strict global certificate-priority policy. Sequential
descriptor fetches and one-at-a-time probing can still delay a healthy candidate.
Large churn, adversarial coverage, delayed healthy hints and physical-network
false-failure rates need broader controlled experiments before any default change.

Execute consumes the prepared selection after the requester discovery runtime
is shut down. It rechecks trust, endpoint, expiry and advertisement compatibility
before dispatch. Every execution error returns directly; no alternate provider
or uncertain expert computation is replayed. The same prepared-execution code
is shared by complete search and early search. Contribution verification and
public enrollment remain separate work.

Finite batches reuse only captured descriptors. They do not refresh discovery,
extend leases or promise complete coverage. After the first prepared execution,
subsequent rows use the retained claim set and normal health-aware selection;
the selected provider can change. Expired or unavailable retained candidates
can make the batch fail. Process-local failure history remains optional and
bounded, and is discarded on process exit.

Use `request_us` (DHT setup through output readiness) and independent CLI wall
time for matched comparisons. Peer/TLS/runtime construction precedes this common
timer in both modes. In early mode, lookup includes metadata preparation, with
overlapping provider/binding/metadata timers marked `overlapped:true`; inference
then measures execution only. Full mode retains sequential lookup followed by
selection/execution. Nested phase medians and sums are not interchangeable with
common request latency. Record chosen replicas, probe counts, cancellation and
coverage alongside numerical equivalence in the single performance index.
