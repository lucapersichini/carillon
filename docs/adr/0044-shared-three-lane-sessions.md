# ADR 0044: share a bounded three-lane provider across control owners

Status: accepted for development-only fixed-trace experiments.

Reuse the existing control actor, SessionPool commit gates and authenticated
provider lanes. Share immutable model weights and one bounded local decoded LRU,
while retaining owner-specific tokens/K/V. Execute each token atomically through
the serial backend; dispatch its selected expert group on one local and two
joined remote lanes when explicitly enabled. Keep the existing single-worker
and scalar paths. Extract the bounded pinned configuration parser for both
adapters rather than introducing a second protocol or discovery dependency.

Make decoded budgets explicit for cache experiments, bounded before model load;
retain default budgets/entry limits. Report cache counters, per-step preparation,
local FFN compute and remote/group walls separately. No latency components are
inferred by subtracting incomparable/overlapping measures.

The first VM topology uses two existing private guests, with one coordinator and
provider colocated. Reverse roles rather than altering the host switch or adding
cloud resources. Preparing both catalogs for reversal does not prove distributed
storage capacity. Physical LAN, mixed independent CPUs, arbitrary generation,
continuous batching, fair/preemptible scheduling, verified contribution and
larger-than-one-host models remain future gates.

See [activation, resource boundaries and reproduction](../benchmarks/shared-multi-provider.md)
and PERF-068 for executed evidence and retained failures.

The guest trial exposed the need to budget the **remaining connection lease**
when deciding reuse. TCP/TLS and QUIC retire before sending a new request if its
whole requested budget does not fit. This avoids deliberately shortening that
request's deadline near the60s connection cap. No application retry/replay or
server-limit extension is introduced. QUIC releases an uncapped retired server
slot before the replacement handshake, retaining the final-ACK rule at request
cap. The old deadline-cap-only QUIC test is replaced by a fresh-connection test
with a response delayed beyond the old remaining lease. PERF-068 retains the
unsuccessful guest trial and independent deterministic before/after regression.
