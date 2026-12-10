# ADR0050: Opt-in expert phase wall clocks

Date: 2026-10-28. Status: implemented; real-checkpoint phase measurements pending.

The real CPU comparison (PERF-072) shows frequent expert-cache misses, but counters
cannot attribute elapsed time to storage, hashing, decoding or numerical kernels.
Add optional cumulative phase clocks to the single-owner RealCatalog. Keep
ordinary execution disabled, all integrity/admission checks, immutable cache
reuse and numerical defaults unchanged.

Record bounded aggregate calls, failures and saturating u64 wall nanoseconds for
source open/read, SHA256, initial structure validation, selection/decoding and
expert compute. Cache access is an inclusive parent containing the load phases;
never sum parent and children. Only reached phases count, including returned
errors. Invalid inputs/absent IDs fail before this scope. No paths, IDs, inputs,
activations or weights are retained by these counters. Enabled catalogs allocate
one fixed-size boxed accumulator; disabled paths take no clock readings.

The owned-cloud developer example exposes local-only --profile-experts and a
versioned optional JSON report. Remote profiling rejects because provider clocks
are not collected. Controller/remote-command service forwarding is now opt-in under --cpu-baseline;
defaults remain off. Profile validation preserves saved partial numerical evidence.
No changes to transport, provider trust, source verification, cache allowance or
resource provisioning. An error aborting the example still emits its diagnostic;
library callers can inspect the retained profile after a returned error.

Wall clocks include scheduling/OS-cache effects and observer overhead, not CPU
cycles or physical SSD service time. Router/dense load/compute, request routing,
source-buffer destruction, key creation and metadata outside the measured scopes
remain unmeasured. The cache interval includes unclassified cache/loader work.
Measure overhead and phase shares on a later frozen cloud campaign before changing
cache policy, eliminating hashes or claiming a storage bottleneck. Tests use
authored tiny fixtures only; they establish semantics, not real-model performance.
