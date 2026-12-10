# Real OLMoE expert reuse census

PERF-078 follow-up, 2026-10-29. One cloud Linux `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)`,4vCPU/32GiB,
Intel Xeon Platinum8375C. This is a structural census, **not inference**.
Model `allenai/OLMoE-1B-7B-0924`, pinned revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`; native BF16 coefficients decoded
exactly to f32, no additional quantization or clustering.

[Anonymized raw results and verification](reuse-audit-real-results.json).
Recheck the structural summary without model files or cloud access:
`python benchmarks/reuse_audit_analysis.py docs/benchmarks/reuse-audit-real-results.json`.

The Rust auditor and cloud conversion come from source `ec4ff0a`; static musl
binary built/tested locally under WSL, then checksum-verified in cloud. The
operator uploads only433,141bytes of code/scripts. All six original checkpoint
files (13,841,125,350bytes) are fetched directly into cloud and verified against
the pinned source SHA-256 manifest, then verified again before conversion.
No pretrained weights are downloaded to the operator workstation.

## Scope and result

Exactly16experts:0/1/31/63 in layers0/5/10/15, of1024declared model experts.
The selection spans four layers but is fixed, nonrandom and not weighted by real
routing demand. Each expert is audited independently; sums below do not measure
sharing across experts. No embeddings/attention/generation or quality tests run.

|Quantity|Observed total|
|---|---:|
|Coefficients inspected|100,663,296|
|Per-expert row occurrences / unique rows|65,536 /65,536|
|32-coefficient block occurrences / unique storage blocks|3,145,728 /3,145,728|
|Unique same-input block operations|3,145,728|
|Zero blocks|0|
|Sum of per-row scalar groups|56,373,234|
|Experts passing current50%block-operation reuse gate|0of16|

No full row or32-value block repeats **within any audited expert**. Gate/up can
share an input scope, down cannot; input offsets also bind an operation.
The current adaptive32-block selector therefore has no reusable block operations
here and should stay on faer. This does not rule out different block sizes,
noncontiguous structure, cross-expert equality or other models; none are measured.

Scalar equal-value grouping is different: it would change100,663,296 scalar
multiplications into56,373,234weighted groups, a theoretical43.9982%reduction.
Per-expert reduction43.8953..44.0795%. This is equality of existing BF16 values,
not new lossy quantization. Distributive grouping adds input summation, indexing,
metadata traffic and possible SIMD/cache costs; floating-point reassociation can
change results. No distributive kernel is executed here and no speedup, storage
ratio, whole-model accuracy or token rate follows from these counts.

Decision: keep the existing faer path for this32-block strategy. The next useful
experiment is matched real-expert faer versus exact scalar/distributive execution,
with build/representation costs, identical inputs and numerical checks. Preserve
the prior scalar-kernel regression in PERF-074; fewer multiplies alone do not
make a backend faster. Do not enable grouping throughout full generation from
this census alone.

## Timing boundaries

|Non-overlapping operator interval|Seconds|
|---|---:|
|Temporary execution role|1.303454|
|Preflight|19.894448|
|Stack creation|201.794973|
|remote-command service readiness|54.701002|
|Code staging/verification|74.819168|
|Cloud source transfers|102.590720|
|Remote audit job and result retrieval|93.271325|
|Result collection to deletion request|1.325978|
|Owned teardown and role verification|257.569229|

Inside the remote job, storage-to-node source receipt69.798869s, verified conversion
12.269575s and the Rust audit process4.967591s. These are nested inside the last
operator interval and must not be added to it. Per-expert inclusive file-read/
SHA/decode/census clocks306.768504..313.000015ms. Source caches, CPU scheduling,
file ordering and load are uncontrolled; one run only. These are diagnostic
costs, not expert inference latency or pure network/SSD bandwidth.

Total decoded payload402,653,184bytes is cumulative across16experts, not concurrent
resident memory. Per-expert decoded limit32MiB, block-record/census limits stay
as documented in the [tool guide](reuse-audit.md). `/proc/meminfo` counters in raw
evidence describe the node, not process peak RSS; no RSS-cap claim is made.

## Validation and lifecycle

The evidence checker validates model/revision, exact selected coordinates,
dimensions/counters, coverage, bounded finite clocks and fingerprints of the
measured Rust sources. Its three unit tests include storage-only repetition,
scalar-only opportunities and rejection of malformed coverage/counts/types.
The earlier82-test cloud kit suite and Linux authored controls remain separate
from this executed real-weight census. No hosted CI or new paid retry is used.

Results were retrieved and checksum-verified. Stack resource deletion, zero owned
active instances and zero owned volumes were verified at07:41:11UTC; temporary
role deletion and supervisor exit followed by07:41:14UTC. No paid retry or other
cloud campaign was launched. Local power protection was released on process exit.
The prospective cumulative reserve was EUR12.48 with tax/FX/uncertainty margins,
without subtracting credits, against the existing EUR15 ceiling. This is not a
bill. At the final read, month-to-date provisional UsageUSD3.7127312490 was matched
by CreditUSD-3.7127312488. This is account-level posted data, not this audit's
isolated cost or proof that every later charge has posted/been covered. In
particular, the difference from the pre-launch reading cannot be assigned to
this audit because older usage can post later.
