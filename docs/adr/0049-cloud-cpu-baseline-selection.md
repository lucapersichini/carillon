# ADR0049: Explicit local cloud CPU backend baseline

Date:2026-10-28. Status:accepted preparation, real measurements pending.

Expose per-call numerical selection on RealCatalog over the same verified cache
entries; preserve execute/infer reference defaults and weight identity. The
cloud-only developer runner selects reference/matrix/faer for both dense and
expert operations, with explicit Par::Seq faer and existing budgets. Non-reference
remote dispatch rejects until providers declare the same policy. No protocol,
public-network or normal CLI behavior changes.

An optional peer faer-cpu feature and guard-free metadata-only capability probe
allow CI/artifact verification without model access. Actual inference retains
all Linux/owned-pilot guards. remote-command service jobs validate the requested policy and returned
metadata before saving; defaults remain compatible with historical jobs/reports.
Build native and jobs together. Cache420MiB and init/loading boundaries must
be reported, not hidden behind a kernel-only speedup claim. No paid launch or
budget reset follows from this code; cumulative cost/auth/teardown gates apply.
