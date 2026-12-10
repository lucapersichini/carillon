# Real OLMoE expert phase profile: partial campaign

Executed 2026-10-28, source `ee7b6c15007767b94c42a3bbc3836b1ad7534d94`,
artifact workflow `40748994052`. [Captured evidence](cloud-expert-profile-results.json)
contains 12 completed local samples, profile counters, route/raw fingerprints,
retained numerical-evidence links and controller clocks. This campaign is
**incomplete**: lease admission stopped it before the third prompt, network fault
checks, recovery and a new independent oracle run. Cleanup is verified.
The earlier [complete CPU campaign](cloud-cpu-baseline.md) remains separate.
PERF-072 in the [performance index](performance-index.md) records both outcomes.

## Method and scope

Same pinned full `allenai/OLMoE-1B-7B-0924` revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`, 16 layers/1,024 experts, original
BF16 checkpoint and F32 native arithmetic. Rust 1.98.1, matrixmultiply 0.3.10,
faer 0.24.4. Reference, matrix and faer select CPU kernels for dense projections
and experts of the same model. All timed requests enable expert profiling.

Three Linux 4 vCPU / 32 GiB (Intel Xeon Platinum 8375C) nodes in a private same-AZ private network/cluster placement;
preflight verifies four vCPUs/32 GiB nominal RAM per node, 64 GiB gp3 block storage each.
block storage is network-backed storage, not a measured local NVMe device. The optional
exact CPU/OS probe fails when local `cloud --version` exceeds its ten-second
startup deadline; the previous cohort's CPU identity is not assumed here.

The CPU comparisons execute locally on one cloud node: one numerical thread,
420 MiB decoded-cache budget, fresh native process/catalog per request. OS file
cache, interference and storage cache state are uncontrolled. Initialization is
reported separately and excluded from native generation walls below. Each request
generates four tokens, with route evidence and the same cache/precision limits.
Weights download, convert and execute only in the cloud.

Completed order: first prompt `The capital of France is`, three rounds in
reference/matrix/faer, matrix/faer/reference, faer/reference/matrix order; then
`Rust is a programming language`, matrix/faer/reference once each. The third
planned prompt has no samples. All completed profiles pass strict schema,
zero-failure, route/cache call-count and inclusive-parent checks.

## Measurements

First-prompt medians, three samples per backend:

| Native phase | Reference | Matrixmultiply | Faer |
| --- | ---: | ---: | ---: |
| Four-token generation wall | 35.7761 s | 30.4890 s | 27.5760 s |
| Decode tokens/s, after first prediction | 0.1900 | 0.2156 | 0.2400 |
| Inclusive expert cache access | 25.4820 s | 25.3488 s | 25.4117 s |
| Expert compute | 7.3304 s | 4.0463 s | 1.5917 s |
| Source read, inside cache access | 4.2351 s | 4.1941 s | 4.1174 s |
| SHA256, inside cache access | 7.7772 s | 7.7870 s | 7.8530 s |
| Initial structure validation, inside cache access | 0.0140 s | 0.0146 s | 0.0145 s |
| Selection/decode, inside cache access | 12.6449 s | 12.5810 s | 12.6486 s |

Cache access contains the four load phases: **never add parent and children**.
Medians of separate phases also need not add to a median wall. For faer, the
ratio of median inclusive cache time to median generation wall is 92.15%.
This identifies repeated loading/preparation as a priority under this deliberately
small decoded cache. It does not establish physical disk saturation: read time
includes file open, metadata, allocation and OS cache; decode includes parsing,
selection/admission, allocation, BF16-to-F32 conversion and tensor validation.
Hashing is useful integrity work, not permission to skip authentication.

Every first-prompt sample has 836 misses, 819 evictions and 188 hits; second-prompt
samples have 896/879/256. Peak decoded payload is 408 MiB: 17 experts of 24 MiB.
Peak process RSS spans 2,321,880–2,323,388 KiB, not a process/OS memory bound.
The observed route unions contain 515 and 577 unique layer/expert pairs for the
two prompts. Those counts describe these traces, not the minimum working set,
all-model residency or future demand. Raising a byte budget alone cannot remove
the catalog's current 64-entry ceiling.

All runs are profiled; there is no matched profiling-on/off overhead experiment.
Do not infer an instrumentation speedup from differences against older cohorts.
Neither these short generations nor the one-thread/small-cache setup establish
best multicore CPU, longer-session, optimized remote-worker or multi-user speed.

## Numerical evidence and incomplete gates

All 12 outputs have exactly identical parsed float logits, greedy IDs, prompt
tokens and complete route traces to their corresponding retained native records
from the earlier successful CPU campaign: 48 predictions and 2,414,592 logits.
The previous records were checked with the handwritten PyTorch 2.5.1+cpu oracle
from original pinned BF16 shards at `1e-4 + 2e-4 * abs(reference)` tolerance.
Each prior native hash is anchored to the published CPU summary; current/prior
raw hashes and the prior oracle-file hash are retained in this report's JSON.

This is an **exact retained-evidence chain**, not a fresh oracle execution or
an official Transformers comparison. The new independent oracle did not run.
No new network fault/recovery gate ran. Previous successful robustness evidence
is preserved, but cannot turn this incomplete campaign into a complete one.

The 45-minute lease was too short for this preparation/control-plane latency
and the controller's remaining-job reservations. A 360-second generation job
needs 420 seconds of remaining lease; the partial-reference job still reserves
1,260 seconds. Both reject after the twelfth sample, preserving the original
`insufficient campaign lease` failure. The guard works; selecting this campaign
window was a planning error. No running code/deadline was changed to conceal it,
and no paid retry followed. Before another launch, admit the entire phase plan
against observed preparation/command costs and explicit per-phase deadlines.

## Preparation and cleanup cost

Non-overlapping controller intervals, also exported in JSON:

| Phase | Seconds |
| --- | ---: |
| Provisioning/readiness | 338.267 |
| Runtime staging/capability checks | 409.194 |
| Cloud downloads | 221.046 |
| Conversion/reference installation | 259.977 |
| Checkpoint distribution to sample plan | 109.369 |
| CPU samples to lease failure | 766.139 |
| Failure to stack deletion request, including evidence collection | 245.633 |
| Stack deletion and verification | 677.099 |

Eighteen verified downloads total 14,045,924,208 bytes. The 180 captured operator
CLI calls consume 2,422.820 summed command-wall seconds, including process
startup/network/service wait. These clocks overlap the controller phases;
they do not identify pure transport latency and must not be added to the table.
The optional probe fails before its first remote hardware request. Raw private
diagnostics remain local; published counters contain no infrastructure identity.

Stack deletion/zero owned instances/zero owned volumes verified at 20:01:13 UTC;
temporary execution-role deletion and supervisor termination at 20:02:55 UTC.
Local power protection is released. Endpoint deletion accounts for much of the
teardown wait; no shared system/network/driver was modified.

The cumulative prospective reserve was USD 6.86 historical plus USD 4.02 for this
campaign, EUR 12.59 after stressed conversion/tax margins, without subtracting
credits. Historical deleted-resource event lifetimes replaced old duration
ceilings; ancillary and uncertainty reserves stayed intact, including the failed
preparation. This is a reserve estimate, not a bill or confirmed credit coverage.

## Engineering decision

Keep faer optional and reference as fallback. Next make catalog cache entry and
payload limits explicit/bounded, test larger residency and repeated requests
without restarting verified immutable weights, and measure cold versus retained
cache behavior. Preserve integrity on misses and content-bound cache keys.
Use authored fixtures for local development; real weights stay cloud-only.
Then repeat fair multicore/whole-generation checks before choosing optimized
distributed-worker policies or scaling to more peers. No new token-rate target
or business-capacity claim follows from these phase measurements.
