# Optional features: operator index
## Cloud expert-cache budget experiment
The existing cloud-only `cloud-generate` driver accepts `--expert-cache-mib N`
for local dispatch only: integer 64–4096, unique override, default 420 MiB.
Combine with explicit CPU backend and optional expert profiling; removing the
flag restores the historical limit. Overrides fail before model I/O if malformed,
duplicate or used remotely. Actual bytes appear in result/capability metadata.
The weight-cache limit excludes dense weights, source/workspace, allocator and
OS file cache; larger budgets may substantially increase process RAM and should
respect user contribution limits. No extra dependency or normal chat option.
Parser boundary/composition tests and an offline mocked campaign harness cover
admission and failure retention; real measurements belong to
[PERF-086](benchmarks/real-cache-sweep.md). The laboratory helper provisions
nothing and preserves the existing owned-cloud guard. No default RAM increase
or production mmap/integrity relaxation is introduced by this option.
## Real-checkpoint driver Auto comparison (experimental)
Build the existing cloud-only `cloud-generate` example with mesh-peer feature
`faer-cpu`, then use local dispatch and `--cpu-backend auto`. Omitting it retains
the driver's reference default; explicit reference/matrix/faer remain available.
Auto selects catalog experts only; attention/head use faer to match the faer
control. Requested policy, actual selected backend, dense kernel and catalog ID
are reported. Unsupported/missing BF16 metadata can produce F32 fallback, which
the BF16 comparison checker rejects. Remote Auto and builds without faer reject
before file I/O. All lab guards and resource limits remain. No extra dependency,
provisioning or model upload is introduced. This is not normal local CLI/chat.
Use `--profile-experts` consistently or omit it from all performance controls.
See [PERF-084](benchmarks/real-auto-preflight.md) for invocation, privacy/budget
gates and offline tests. [PERF-085](benchmarks/real-auto-generation.md) now records
21 complete OLMoE CPU generations passing independent verification, with actual
BF16 selection and favorable short faer comparisons. The historical driver
default remains an explicit reference control; managed local Auto was already
the default. This does not enable remote Auto or validate production throughput.
The lab-only `cloud-pilot/full_checkpoint/auto_generation.py` executes the
frozen 18 unprofiled/3 profiled schedule from a validated owned runtime spec.
It checks the staged binary digest, preserves partial native results, verifies
with original-shard PyTorch and uploads evidence before teardown. Python is a
lab/oracle dependency only. No resource creation occurs in this helper. Its
cloud guard prevents ordinary local model execution. The operator must enforce
lease/budget and cleanup; do not invoke to disable. No extra Rust dependency.
## Managed local generation: Auto is the default
Mesh-model now includes `bf16-cpu` in its default build. `CatalogProvider::new`
uses Auto; `GreedyModel::generate_catalog` requires no opt-in to this policy.
Declared original BF16, input 512–2048, hidden 256–1024 and runtime AVX2/FMA
select BF16. Otherwise Auto uses faer if separately built, or F32 reference.
Explicit F32/forced BF16 controls and mesh-model-only no-default-features builds
remain available. Shared cache/output/session limits apply. No implicit rounding
or hidden retry. Dense head/attention policies and old callback/CLI/cloud drivers
are unchanged. See [scope, controls and limits](architecture/automatic-catalog-generation.md)
and [PERF-083](benchmarks/generation-bf16.md), including noisy timing controls.
`generation-bf16-bench` additionally needs faer-cpu and a new output directory.
It writes/retains authored local BF16 catalogs and compares full generation with
all-logit/token/route gates; no pretrained download or provisioning. Omitting
invocation disables this benchmark; no additional dependency is introduced.
## Explicit BF16 catalog and shared typed cache
With mesh-model `bf16-cpu` (now included by default), explicitly call
`RealCatalog::execute_bf16` or `infer_bf16` with Auto/Portable kernel policy.
Existing F32 execution/defaults are unchanged. One per-catalog LRU/weight budget
includes both formats, with separate representation/content keys and verified
original-BF16-only loads. Disable via no-default-features or use F32 APIs;
no historical CLI/peer/callback mode is switched. Cache metrics/profile cover both
formats. Budgets exclude source/router/workspace/allocator/RSS; warm snapshots
are immutable, while reloads recheck integrity. Adaptive CSE remains F32-only.
See [contracts/tests](architecture/bf16-catalog-cache.md) and ADR0059.
The separate `catalog-bf16-bench` example needs `bf16-cpu,faer-cpu`, accepts only
a new directory and creates/retains small authored catalogs. It does not accept
pretrained data or provision resources. No new dependency or unsafe integration
code. [PERF-082](benchmarks/catalog-bf16.md) separates cold decoded loads,
resident compute, equal-budget capacity benefits and numerical limitations.
## Experimental original-BF16 CPU adapter
`bf16-cpu` is now a mesh-model default and forwards to mesh-engine; standalone
mesh-engine retains its explicit feature. Library APIs: owned BF16 tensors/SwiGLU, checked aggregate
weight/workspace budgets and original-BF16 checkpoint import; no implicit F32
rounding. Disable with a mesh-model-only no-default-features build or explicit F32 interfaces.
`Bf16Kernel::Auto` detects x86-64 AVX2/FMA with a portable fallback;
`Portable` explicitly uses the same blocked fused reduction without calling
the intrinsic kernel. No GPU, driver, network or new dependency. Logical
budgets exclude source/input/allocator and fixed stack; no RSS cap or mmap.
Faer, scheduler, peer/generation and ordinary CLI defaults remain independent
and unchanged; the explicit catalog/cache extension is described above.
No unrestricted public participation mode is added.
The optional `bf16-adapter-bench` additionally needs `faer-cpu`, accepts only
authored fixed cases/no arguments or `--smoke`, and reports distinct f64-contract
and historical serial-parity outcomes. Either failure retains all JSON and
returns nonzero. Windows local tests and measurements do not imply Linux/ARM,
real-model or distributed validation. The [API/commands/limits](architecture/bf16-cpu.md),
[ADR0058](adr/0058-experimental-bf16-owned-cpu-adapter.md) and PERF-081 document
source and workspace accounting, unsafe-boundary tests, measured gains and
remaining numerical limitations.
Measured adapter status: two24-case authored Windows sweeps, all adapter/f64
checks and96Auto/Portable bit comparisons per sweep pass;4cases each still
fail historical serial parity, keeping the diagnostic exit nonzero. Eight new
library tests and336combined-feature workspace tests pass. The adapter is not
promoted to production defaults. See [retained results](benchmarks/bf16-adapter.md).
## Authored lossless-storage and operation-reuse experiment
Off unless explicitly invoked: `cargo build --release -p mesh-model --features
faer-cpu --example lossless-reuse-bench --locked`, then the built executable
with no arguments (full fixed sweep) or `--smoke`. Use the native-target build
instructions in the [method guide](benchmarks/lossless-reuse.md) for comparable
CPU measurements; do not distribute that CPU-specific binary. No model inputs,
network, cloud resources, new dependencies or runtime policy changes. Omit to
disable. Fixed authored BF16 weights are preserved exactly; product/pair reuse
reassociates arithmetic and is not bit-exact for arbitrary inputs. Logical
weight budget is 512 MiB, not an RSS cap; all representations coexist, plus
builders and bounded row/product scratch. Numerical failures stay in JSON and
return a failing exit code. No automatic selection/adoption. The method guide
and PERF-080 distinguish measured gains, regressions and pending real-model
validation; the existing adaptive catalog option is independent.
Windows screening now includes explicit, guarded AVX2/FMA dot/decode/gather
helpers and a scalar fallback, with narrowly scoped benchmark-only unsafe code.
Eleven release tests and exhaustive finite BF16 reconstruction pass. Three full
numerical sweeps retain failure status on two outlier/cancellation cases each;
do not advertise them as fully validated. BF16 storage/SIMD improves eligible
large authored cases; exponent coding saves space but adds decode cost; pair
reuse results are mixed versus the stronger BF16 baseline. No real-model gain
or automatic runtime choice. See PERF-080 and the guide for raw evidence,
source fingerprints and the optional bounded Windows launcher.
## Resident catalog faer/distributive benchmark
Off unless explicitly invoked: `cargo build --release -p mesh-model --features
faer-cpu --example catalog-distributive-bench --locked`, then built binary
`catalog-distributive-bench CATALOG MAX_EXPERTS [--cloud-lab]`. Bounds1..16experts,
64MiB source/32MiB decoded/96MiB logical group payload, input/hidden<=2048.
Normal CLI/runtime policies unchanged. Local execution permits authored catalogs;
pretrained execution requires the dedicated Linux cloud marker/environment/flag.
Read-only, JSON stdout, no network or downloads in the Rust tool. Omit to disable.
Both resident representations use RAM; temporary builder copies, scratch and
allocator/RSS are separate. Same coefficients and f32 precision; group arithmetic
reassociates sums. Fixed numerical tolerance and5paired rounds use8synthetic
vectors, not real Transformer activations or full-generation accuracy validation.
Local Windows/WSL authored controls and the16-expert cloud comparison pass
numerical checks. This grouped prototype loses25.69..27.47times against faer
and uses61.9..62.3%more logical payload; it is not promoted to the runtime.
`campaign_kind:"expert-benchmark"` explicitly permits one dedicated cloud node,
retaining full-source/64GiB/TTL/resource and cumulative budget guards; generic
inference staging rejects diagnostic plans. No implicit provisioning or paid retry.
[Method, commands and limits](benchmarks/distributive-catalog.md),
[ADR0056](adr/0056-matched-real-expert-distributive-benchmark.md), PERF-079.
The raw report and paired-window checker are linked in the method guide.
`python benchmarks/distributive_analysis.py REPORT.json PRIOR_CENSUS.json`
validates bounded metadata and prints medians/ratios without weights or cloud.
Three unit tests cover numerical failures, wrong pairing/counts and malformed
metadata. Exact owned cleanup was recovered after a supervisor credential expiry;
all instances/volumes/stack/temporary role are verified gone. [ADR0057](adr/0057-reject-current-scalar-group-kernel.md).
## Read-only exact reuse census
Off unless explicitly invoked. `cargo build --release -p mesh-model --example
catalog-reuse-audit --locked`, then `catalog-reuse-audit TRUSTED_CATALOG_DIRECTORY
MAX_EXPERTS` (use the built path; `.exe` on Windows). No optional Cargo feature,
download, inference, quantization, plan selection or file writes; JSON to stdout.
Requires a trusted prepared `mesh-gated-catalog-v1` catalog, not an arbitrary model
directory. Bounds expert prefix1..4096, source64MiB/file, decoded32MiB/expert,
262144blocks and256MiB logical census envelope. Source/router/decoded buffers and
allocator/RSS are separate; the library permits bounded overrides. Default
inference, profiling and adaptive/cache contents are unchanged. Omit to disable.
Counts storage duplicates separately from same-input operation reuse and per-row
scalar distributive groups. Coverage is explicit; no speedup/compression claim.
The library exposes `audit_expert_reuse`, `RealCatalog::audit_reuse` and
`ReuseAuditLimits`. Tested locally on authored F32/BF16, including negative and
integrity cases; the static Linux binary also passes under WSL on authored files.
Real-weight execution evidence is now limited to the16-expert cloud census below;
whole-model applicability remains unproven. The optional Python
validation harness creates only a new caller-selected directory of authored
files; it does not fetch a model. [Commands, privacy, budgets and results](benchmarks/reuse-audit.md),
[ADR0054](adr/0054-read-only-exact-reuse-census.md), PERF-078.
The cloud kit additionally accepts explicit `campaign_kind:"reuse-audit"`, exactly
one `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` and `full_checkpoint_download:true`; default/missing kind retains
the3/4-node inference restriction. Diagnostic plans cannot enter inference
staging/run commands.64GiB root and existing source-integrity/private-network/
TTL/reserve guards stay required. Cloud-only `full_checkpoint.reuse_catalog`
converts16fixed experts across four layers from already verified pinned sources,
without PyTorch or inference. Preparation alone is not a cloud result;
fresh authentication/pricing/cumulative budget and owned cleanup remain mandatory.
Disable by omitting the mode/command; let any active cleanup finish.
The [single-node real-weight audit](benchmarks/reuse-audit-real.md) has now run
on16fixed OLMoE experts with verified source checksums and complete owned cleanup.
No within-expert32-block/row repeats; scalar groups suggest43.9982%fewer multiplies
in theory. No generation, backend A/B speedup or whole-model quality test was run.
Read-only `python benchmarks/reuse_audit_analysis.py REPORT.json` validates bounded
metadata/counters and prints a structural summary; no weights/cloud/dependencies
needed. Three analysis tests cover malformed input and storage/operation/grouping
distinctions. [ADR0055](adr/0055-real-weight-reuse-census-decision.md).
## Adaptive catalog library execution
Off by default, under `mesh-model` feature `faer-cpu`; tested locally on Windows
with Rust1.98.1. Enable on an already opened `RealCatalog`:
```rust,ignore
catalog.set_adaptive(Some(mesh_model::AdaptiveConfig {
    allow_reassociation: true,
    ..Default::default()
}))?;
let output = catalog.execute_adaptive(expert_id, &input)?;
// Or catalog.infer_adaptive(&input)? for existing sparse routing/aggregation.
catalog.set_adaptive(None)?; // drops decisions/plans; adaptive calls now fail
```
Normal `execute`/`infer` and CLI/peer/full-generation dispatch stay unchanged.
Default config has `allow_reassociation:false`, selecting faer without analysis.
Zero calibration/plan/build budget also disables CSE selection. No runtime CLI
flag exists. CSE reorders f32 sums; numerical probes are not a model-accuracy proof.
No activations or weights are retained in plans. Metadata/plans survive decoded
weight eviction only within this catalog/process; every reload still verifies
the trusted file digest. Configuration changes reset the namespace. Decision LRU
eviction permits retuning; plan-only eviction rebuilds indices without retuning.
Failures demote to one local faer attempt; no remote invocation replay.
Defaults:1024decisions (maximum4096),64MiB aggregate retained plan payload
(maximum128MiB),128MiB construction envelope (maximum256MiB),262144records
(maximum1048576),32MiB candidate weights (maximum256MiB),1MiB execution workspace
(range16bytes..64MiB),100ms calibration admission (range0..1000ms). These are
logical limits, not RSS/allocator caps; weight-cache budgets are separate.
Calibration is synchronous on first use, excludes plan building and does not
preempt admitted kernels. Profiling optionally times cold preparation inside
compute; `cold_selection_ns` includes initial `plan_build_ns`, so do not add them.
`adaptive_metrics`, `adaptive_context`, `adaptive_decision` expose local status.
No network/credentials needed. Reproduction creates authored files at a new
caller-selected directory; remove only that directory when finished.
[Measured benefits and regressions](benchmarks/runtime-adaptive-catalog.md),
[ADR0053](adr/0053-catalog-adaptive-decision-lifetime.md), PERF-077. Complete
generation and Linux adaptive-runtime validation remain pending; the separate
16-expert census above measures repetition without executing this API.
## Cached faer/block-CSE selector benchmark
Benchmark-only, normal runtime unaffected. Activate with
`cargo run --release -p mesh-model --features faer-cpu --example adaptive-operation-bench --locked`.
Rust1.98.1/existing faer feature; tested locally on Windows, one numerical thread,
authored weights only, no network/cloud. Default `--calibration-ms 100`, accepted
finite0..1000;0 forces faer without selector sampling/plan/calibration. The forced
CSE comparison still runs in the benchmark; omit the command to disable entirely.
At most192sampled blocks before optional full planning; insufficient repetition,
memory-payload admission, probe accuracy or measured margin keeps faer. Budget
limits admission of calibration calls, not synchronous preemption or plan setup.
Choice/function pointer persists per immutable prepared expert, never intermediate
values across calls. No hot analysis/calibration. Comparison representations and
scratch consume RAM; logical payloads are not RSS bounds. Configuration changes
and cache eviction are handled separately by the opt-in catalog API above;
this original benchmark still owns its prepared experts and function pointers.
Fixed numerical probes/held-out inputs are not a real-model accuracy guarantee.
[Method/results](benchmarks/adaptive-operations.md),
[ADR0052](adr/0052-cached-expert-kernel-selection.md), PERF-076 in the index.
## Common block-operation benchmark
Benchmark-only; run
`cargo run --release -p mesh-model --features faer-cpu --example block-operation-bench --locked -- --rounds 5 --target-ms 30`.
Omit the command to disable. Rust1.98.1/existing faer CPU feature; tested locally
on Windows. Bounded rounds/target as `--help`; emits JSON. No checkpoint/network,
quantization or runtime-default change. Compares block storage alone with actual
per-input operation reuse within projections and across gate/up. Down uses an
independent hidden-input scope; no cross-token/request value cache. Source/plan
construction uses temporary RAM/CPU; encoded and memo payloads exclude process
RSS and builder metadata. Blocking may reassociate sums; CSE preserves blocked
bits and rejects large dense-reference deviations. No-repeat controls regress;
this authored harness does not establish real-model rates or cross-expert graphs.
The separate16-expert census above measures only its declared real-weight scope.
[Method/results](benchmarks/block-operations.md), PERF-075 in the performance index.
## Exact weight reuse and distributive benchmark
Benchmark-only, off normal runtime paths. Activate with
`cargo run --release -p mesh-model --features faer-cpu --example exact-reuse-bench --locked -- --rounds 5 --target-ms 30`;
omit this command to disable. Requires Rust1.98.1 and the existing faer CPU feature,
Windows/Linux; no Python, pretrained weights, network or cloud. `--help` lists
bounded odd round counts1..19 and reference calibration target10..1000ms.
Runs authored full SwiGLU and fixed eight-expert aggregation, one thread; emits
JSON including preprocessing, weight/index payload, error and rotated timing data.
Stores exact f32 values: no rounding/quantization. Row/complete-expert interning
preserves same-kernel bits; distributive sums change reduction order and can fail
fixed tolerance on cancellation. Negative controls and nine tests are included.
Memory counters exclude builder scratch/other variants/allocator/workspaces/RSS;
CPU and transient RAM are consumed only while invoked. No interaction with runtime
profiling, remote dispatch or expert cache settings. Results are conditional on
authored duplicates, not real-model gains. [Reproduction/results](benchmarks/exact-reuse.md),
[ADR0051](adr/0051-exact-weight-reuse-experiment.md), PERF-074 in the performance index.
## Expert load/compute profiling
Off by default. Library: `RealCatalog::set_profiling(true)` starts a fresh epoch;
`profile()` returns aggregate counters; `set_profiling(false)` discards counters
and disables clocks. Enabling again resets clocks without clearing verified cache
entries or existing cache metrics. Works with reference/matrix/faer on CPU on
Windows/Linux; normal CLI and peer providers do not expose this option.
Owned Linux cloud developer example only (all existing cloud guards required):
append `--profile-experts` after `--cloud-lab`, optionally together with
`--cpu-backend reference|matrix|faer`. Omit the flag to disable. Requires
`model-generation` or `faer-cpu` build as below. Capability JSON declares
`expert_profiling: true`. Non-local dispatch, repeated flags, unknown/malformed
options reject before model I/O. Controller `--cpu-baseline --profile-experts`
now forwards it; remote-command service jobs accept strictly Boolean `profile_experts` only for
local dispatch. Defaults remain off. Matching capability is required before
download. Counters are checked against routes/cache; completed records remain
eligible for partial oracle after a profile failure. Sample/resource/deadline
limits are unchanged. This feature launches no campaign by itself.
Successful generation JSON adds `expert_profile: null` when off, or a
`mesh-expert-profile-v1` object with `scope: catalog-experts-only`. Each phase has
`calls`, `failures`, `wall_ns` (saturating u64, elapsed wall time, clock resolution
platform-dependent). `cache_access_inclusive` contains `source_read`, `sha256`,
`structure_validation` and `decode`; do not add it to those children. Compute is
separate. Read includes file open/metadata/allocation and OS cache; decode includes
parser revisit, selection/budget checks, allocation, BF16/F32 conversion and
tensor validation. Cache hits add no load phases. Failed reached phases count;
no retry or integrity bypass. Invalid input/absent ID is outside scope. Library
counters survive returned errors; fatal example errors emit only diagnostics.
One fixed boxed accumulator/catalog when enabled; no per-expert event history,
paths, input/weight data, background telemetry or network traffic. Catalog/router
initialization, dense execution, routing and other work outside scopes are
excluded. Wall time is not hardware disk latency or CPU utilization. Profiling
perturbs timing; observer overhead remains unmeasured. A
[partial real-checkpoint campaign](benchmarks/cloud-expert-profile.md) measures
12 local samples, with exact retained-evidence identity to previously oracle-checked
native outputs. New oracle/fault/recovery gates were not executed after lease
admission failed; cleanup is verified. These are small-cache/one-thread phase
shares, not a production backend or persistent-cache speed claim.
Authored-fixture tests cover misses/hits, reset/disable, admission/read/hash/
structure/decode/numeric failures and backend parity. [ADR0050](adr/0050-opt-in-expert-phase-profiling.md),
[PERF-072](benchmarks/performance-index.md). No cache budget or default changes.
Separate authored-fixture benchmark:
`cargo run --release -p mesh-model --example catalog-cache-bench --locked -- NEW_FIXTURE_DIRECTORY`.
No build feature required; reference CPU only on Windows/Linux. Requires a new
directory under an existing parent, writes six tiny synthetic files retained for
inspection and emits bounded JSON. Omit the command to disable; no background,
pretrained model or network access. Three rotated budgets and empty/retained
cache are compared with bitwise output checks; measured on Windows. OS cache,
RSS, storage/power state and observer overhead are uncontrolled/unmeasured.
[Evidence, limitations and reproduction](benchmarks/catalog-cache-profile.md).
## Bounded cloud CPU comparison profile
Controller `--cpu-baseline` defaults off; omit it for the historical full campaign.
It still requires --execute, a fresh frozen3-node plan, exact clean artifact
commit, authenticated owned resources, expiry and cleanup. It runs15local
reference/matrix/faer requests plus existing four fault checks and one reference
QUIC recovery, then unchanged independent-logit/greedy verification (max16records).
It verifies new compiled route-trace capability before checkpoint download and
checks matching policy/budget/thread/complete route evidence for fair local work.
Changed/missing routes fail; successful partial records are retained/verified
without converting failure into success. No numerical tolerance, request limit,
resource allowance or paid budget is enlarged. Kernel1thread/cache420MiB unchanged.
Requires the faer-capable static artifact and matching controller/jobs. Real
weights run only in the owned Linux cloud; operator PC handles metadata/results,
not model upload/execution. Native route IDs are additional bounded experimental
metadata; record privacy/activation caveats still apply. CPU profile has3repeats
for its first prompt and single observations on the other two: no p99/scaling
claim. [Full method](benchmarks/cloud-full-checkpoint.md#bounded-cpu-baseline-campaign-profile).
The [executed cloud comparison](benchmarks/cloud-cpu-baseline.md) passes 15local
CPU samples, all four fault checks and one distributed reference QUIC recovery;
61predictions pass independent PyTorch comparison. Faer improves this constrained
one-thread real workload; decoded-cache churn, OS cache and lack of a matched
multi-core baseline limit generalization. Earlier failed campaigns are retained.
## Cloud-only CPU baseline selector
Developer example `cloud-generate` retains reference defaults. Build with
`--features model-generation` for reference/matrix, or `--features faer-cpu`
on mesh-peer to also compile faer (this implies model-generation). The separate
static cloud artifact now includes that capability; ordinary peer/CLI defaults
and worker backends are unchanged. `--cpu-capabilities` prints bounded metadata
without reading model files, contacting peers or needing cloud authorization.
It is the only new guard-free path and cannot execute inference.
On the owned Linux cloud laboratory, append `--cpu-backend reference|matrix|faer`
after `--cloud-lab`. Default/disable is omit the option or select reference.
The explicit backend changes both attention/head projections and catalog expert
execution. Non-reference is admitted only for `local` dispatch; serial/parallel
remote combinations reject before model loading, preventing silent mixed-policy
benchmarks. Missing compiled faer/unknown/malformed options reject too. Existing
Linux/environment/bootstrap guards still protect all inference. No normal chat
CLI, background execution or cloud provisioning is enabled by this flag.
`RealCatalog::execute_with_kernel` reuses the verified immutable cache entry;
existing execute/infer remain reference. Identity/integrity,420MiB cloud expert
cache, context/scratch budgets and one numerical thread are unchanged. JSON
adds cpu_backend/kernel_threads/cache_budget_bytes; remote-command service jobs accept the optional
cpu_backend field and refuse saving a result claiming a different policy.
Legacy jobs/reports default to reference. Builds/CI use synthetic fixtures and
capability probes only; actual new-backend OLMoE/cloud measurements are pending.
See [the cloud procedure](benchmarks/cloud-full-checkpoint.md#cpu-backend-comparison-preparation),
ADR0049 and PERF-072. Native code/source plus matching jobs must deploy together.
Cloud launch still requires current account/quotas/prices, cumulative gross
budget reconciliation and verified teardown; credentials or credits alone do
not reset the existing limit. No model weights are uploaded from the workstation.
## Sequential faer CPU backend (R2)
`faer-cpu` is off by default in mesh-engine/mesh-model. Enable explicitly with
Cargo `--features faer-cpu`, then opt in through `ProjectionKernel::Faer` for
CausalAttention/DecoderStack and OutputHead setters, and `GatedKernel::Faer` in
the expert provider. These remain separate choices: stack setter covers only
attention projections. Deactivate with Reference policies/omit feature; enabling
the build alone does not change execution defaults or the ordinary CLI.
The cloud-only developer selector above is explicit.
Faer0.24.4 is std-only/default-features disabled; each numerical call explicitly
uses Par::Seq. Compiles alongside parallel-cpu without enabling nested numerical
threads; combined pool/faer performance is not measured here.
Safe borrowed f32 row-major/transpose views, runtime CPU dispatch and thin-output
matvec paths. No weight-bank copies, Python/native BLAS, GPU or new unsafe code.
Existing dimension/finite and payload admission remains; internal packing,
allocator metadata and RSS are outside payload bounds. CPU-only Windows/Linux
numerical CI; measured performance is Windows x86-64 only. No background
contribution/network/model download or resource provisioning. Forty optional
locked packages increase initial compilation/dependency cost. Invalid shapes,
nonfinite/overflow outputs and insufficient budgets return errors.
`cpu-faer-bench` requires the feature; native round/iteration bounds1..20,
optional Python runner requires generic metadata/new output and owns a300s
child deadline with cleanup on interruption. It compares reference/matrix,
faer experts-only/dense-only/all, with exact routes/greedy and full-logit tolerance.
[All evidence and activation](benchmarks/cpu-faer.md), ADR0048/PERF-072. Synthetic
benefit is not an OLMoE/Qwen/cloud speedup; small dense-only regression retained.
The separate [real-checkpoint cloud result](benchmarks/cloud-cpu-baseline.md)
confirms a whole-request benefit under one-thread/small-cache conditions.
No default backend switch before cache/residency and multi-core validation.
## Local expert worker pool (R2)
`parallel-cpu` is off by default in mesh-engine/mesh-model; enable explicitly
with Cargo `--features parallel-cpu`, then create `LocalExpertPool::new(1..=4)`.
Call its synchronous `execute` with1..32resident expert references, shared input,
workspace payload budget and explicit GatedKernel. Use the documented summed
scratch/output estimator. `&mut` serializes submissions per pool, all work joins,
results/error order remains the caller's; no retry or detached jobs. Default
builds and ordinary CLI/cloud examples do not create a pool. Omit the feature
and use direct expert calls to deactivate; dropping a completed pool signals
its idle workers to terminate. Existing dense ProjectionKernel is independent.
The measured comparison keeps all kernels reference and dense work serial.
Private Rayon1.12.0 pool, fixed workers and requested2MiB stack each; no global
pool/environment-selected worker count. Weight/input borrowing avoids weight
copies. Invalid worker/group counts, inputs, mismatched widths and insufficient
payload budgets reject. Packing/allocator/list/thread-stack memory is outside
payload bounds; no process CPU/RSS quota or preemptive cancellation. Multiple
pools can coexist, so this is not a process-wide thread limit or R4 fairness.
CPU-only cross-platform Rust; Windows/Linux numerical correctness in CI,
Windows x86-64 performance measured. No network, model download or background
contribution required; Python is optional developer reporting only. Benchmark
`cpu-parallel-bench` requires this feature, bounds round/iteration1..20; runner
requires generic metadata/fresh output and has a300s deadline.
[Activation, all results and limits](benchmarks/cpu-local-parallelism.md),
ADR0047/PERF-072: larger synthetic top4 can benefit; small/top2 can regress.
Seven worker threads coexist across the three benchmark pools plus the caller;
only one selected pool executes a group. No general speedup, real-checkpoint
or network conclusion; threaded dense/GEMV and cloud validation remain pending.
## Dense CPU projection experiment (R2)
Library-only `ProjectionKernel::MatrixMultiply` is opt-in through
`CausalAttention::set_projection_kernel`, `DecoderStack::set_projection_kernel`
and `OutputHead::set_projection_kernel`. Default and deactivation are
`ProjectionKernel::Reference`. Stack selection covers Q/K/V/O only; set the
output head separately and select `GatedKernel::MatrixMultiply` in the expert
provider to reproduce the combined benchmark. Norm/router/attention scores stay
reference; no normal CLI/cloud-model option is added. Exclusive setters cannot
change live borrowed sessions. No extra build feature is needed: the existing
matrixmultiply0.3.10 dependency dispatches CPU kernels; f32 and platform
fallbacks remain available. Windows/Linux numerical paths are covered in CI;
performance is measured only on Windows x86-64. Internal GEMM packing is outside
payload budgets; no hard RSS/CPU quota or background contribution is enabled.
No networking, model download or private input is required by the synthetic
example. Python is optional for metadata/memory reporting; production stays Rust.
Activate the bounded developer experiment with `cargo build -p mesh-model
--example cpu-decoder-bench --release --locked`, then the runner/direct native
command in [the report](benchmarks/cpu-decoder-baseline.md). Both round and
iteration arguments are1..20, runner deadline300s; a fresh output directory
and generic metadata are required. Debug/incomplete/reordered measurements are
rejected. Omit the example/runner to disable it; normal execution is unchanged.
The whole synthetic medium workload regresses with matrix, small/large have
no reliable winner; reference stays default (ADR0046/PERF-072). Real checkpoint,
threaded baseline and SSD/distributed comparison remain unmeasured here.
Blocking TCP/TLS deadline errors now use `TimedOut` with deadline context on
Windows and Unix; the private deadline stream restores blocking mode first.
No flag is added. Busy session/provider/QUIC admission and unrelated I/O errors
retain their existing kinds; cancellation and budgets are unchanged. Local
synthetic transport tests exercise these boundaries; the later cloud TLS
timeout assertion now passes. The recorded QUIC timeout was Other; the local
correction below addresses that separate path.
QUIC now preserves typed Quinn connection/idle timeout causes as `TimedOut`,
including nested stream failures, without changing busy admission or deadlines.
Local synthetic silent-UDP tests pass for inner/outer deadlines and a subsequent
explicit request to an authenticated peer on the same port. The historical
full-checkpoint cloud fault gate has not been rerun with this fix.
The opt-in cloud-generation example now emits versioned JSON errors on stderr
(`mesh-cloud-generation-error-v1`, code/message), nonzero exit and no success
stdout on error. Message is capped at 2,048 characters. The matching job accepts
only structured codes, capped at16KiB UTF-8; `timed_out` is required for a timeout
assertion. Busy/auth/config/generic errors, legacy free text, malformed output
and partial success fail the check. No separate flag disables this contract:
omit the cloud example/campaign to disable the feature, and deploy its matching
binary/job artifact together. Successful output, ordinary CLI and peer protocol
are unchanged. Diagnostics may retain error context/paths in private lab logs;
anonymize evidence before publishing. No automatic retry is implied.
**Cloud orchestration is not part of this repository.** The scripts that provisioned rented machines for the cloud experiments (stacks, staging, launchers, readiness checks) are not published, so their options are not documented here. The experiments themselves (what ran, on which hardware, the results and their limits) are in the reports under `docs/benchmarks`, indexed by the [performance index](benchmarks/performance-index.md). The programs those experiments ran on the machines (`cloud-generate`, `multi-model-peer`, `qwen-ring-node` and the others) are in this repository and are documented in their own sections.
The library-only `mesh_model::GreedyModel::generate` supports bounded variable
prompt IDs and greedy feedback using a caller-supplied full embedding table,
`DecoderStack`, `OutputHead` and grouped expert provider. It adds no CLI command,
model downloader, cloud resource or new default. Construct `GreedyModel::new`
and pass explicit `GenerationLimits` (prompt1..128 IDs, new tokens1..64,
optional valid EOS, separate payload budgets). Omit the call to disable it.
It is platform-independent and requires no extra Cargo feature. Weight loading,
tokenization/text decoding, transport, provider timeouts and admission across
users remain caller-owned. Observer callbacks see complete logits; providers
can see intermediate activations. A failed callback aborts without automatic
retry; external callback side effects are not transactional. Synthetic tests
cover feedback, EOS, exact ties, full-prefix equivalence, isolation and failure.
This is preparation for the [cloud-only full checkpoint experiment](benchmarks/cloud-full-checkpoint.md),
not evidence that that experiment has run; PERF-070 records its current status.
The opt-in f32 SwiGLU CPU comparison adds library
`GatedExpert::execute_with_kernel(..., GatedKernel::MatrixMultiply)` and optional
`compare-generation GENERATION_DIRECTORY matrix`; default/reference is unchanged.
Only expert projections use the pinned runtime-dispatched numerical library;
there is no quantization, AVX512/AMX backend, remote-kernel flag or global setting.
The optional `cpu-kernel-bench SOURCE ROUNDS ITERATIONS` and PowerShell7
`cpu-gated-kernels.ps1 -Source SOURCE -Output .local-lab/NEW` compare resident
experts and the full fixed trace. Rounds6/Iterations5 default, bounds1..20/1..100;
`-SkipGeneration` explicitly omits full-model checks. Exact build, resource/
packing limits, privacy/cleanup, ISA detection and rejected options are in
[the guide](benchmarks/cpu-gated-kernels.md), ADR0045/PERF-069. The numerical
exporter/offline gate requires full-model ABBA; hot-only SkipGeneration output
is not sufficient. Measured results are mixed and the default remains reference.
The new development example `multi-model-peer` is off unless built/invoked with
`cargo build -p mesh-peer --example multi-model-peer --features model-generation
--release --locked`. Its explicit `check ... CONFIG_JSON serial|parallel` selects
sorted serial execution or up to three concurrent compute lanes (one local, two
pinned remote shards); no ordinary `mesh-cli` or session-service default changes.
Configuration is bounded to two distinct peers, with matching model/shard
inventories, loopback by default and trailing `--private-lab` for explicit RFC1918
IPv4. Activations are visible to those peers. Payload/cache/workspace bounds do
not bound whole-process RSS, transport threads or aggregate CPU. Every dispatcher
helper is joined on returned errors; no automatic fallback or transparent retry.
Disable by omitting the example/feature or stopping its owned processes. The
optional `benchmarks/multi-provider.py` uses existing verified fixtures and
hardlinked disjoint stores, starts only its own local processes, runs matched
serial/parallel or admission-only windows, and preserves private files/logs.
No model download, GPU, VM, firewall/driver or cloud provisioning. Exact flags,
defaults, rejected combinations and resource/cleanup limitations are in the
[guide](benchmarks/real-multi-provider.md); ADR0043/PERF-067 record executed
Windows validation and the limited single-host latency comparison.
Persistent TCP/TLS and QUIC now renew a connection **before** a new explicit
request when the remaining60s connection lease is shorter than its requested
operation budget. Limits and opt-in flags are unchanged; there is no replay.
Near-expiry handshakes may cost more than reuse; capped QUIC responses keep the
existing final-ACK handling. See PERF-068 for regression/guest validation.
The opt-in shared-user adapter now accepts the separate tail
`--multi CATALOG CONFIG_JSON CACHE_MIB serial|parallel` on `session-service serve`
or `serve-load`; omitting it preserves local/single-worker behavior. Worker
`multi-model-peer serve` accepts optional trailing `CACHE_MIB` before
`--private-lab`, default420. Budgets24..2016 MiB bound decoded payload only.
The PowerShell7 supervisor adds `-TwoProviders` (off), `-LocalCacheMiB` (840) and
`-WorkerCacheMiB` (420); cache overrides require TwoProviders, which requires
Catalog. ParallelExperts remains off and explicit; transport defaults TLS.
The separate elevated `test-multi-session-hyperv.ps1`/`multi-session-guest.ps1`
campaign requires the recorded stopped private lab and a prior deployment;
it prepares role reversal, scoped guest rules and owned-process/VM cleanup.
It does not provision guests or change host networking. Explicit commands,
privacy/resource effects, rejected combinations and disable/cleanup behavior
are in [the guide](benchmarks/shared-multi-provider.md), ADR0044/PERF-068.
The authenticated development examples `session-service` and `full-model-peer`
accept trailing `--private-lab` to allow explicit RFC1918 IPv4 expert endpoints.
Default remains loopback; public/wildcard/link-local endpoints and zero port are
rejected. This does not expose the session-control actor, add discovery or add a
normal CLI mode. Pinned mTLS, bounded payload/cache/session limits and deadlines
remain required. A QUIC client uses an ephemeral wildcard IPv4 UDP bind to route
to its opted-in private peer; intermediate activations are visible to that peer.
Disable by omitting the flag. `benchmarks/test-session-hyperv.ps1` invokes the
separate guest supervisor, starts only the two manifest-owned initially-Off
Windows11 guests and tests all three expert transports. It checks disk reserve,
copies/hash-checks disjoint selected-weight subsets, creates peer-restricted
temporary guest TCP/UDP17881 rules and removes those rules/processes before
restoring Off states. Copied files, keys and private logs remain for evidence;
no automatic deletion, compaction, driver or cloud installation. Elevated owner,
existing dedicated Hyper-V manifest, verified fixture/catalog and release
examples are prerequisites. See [exact command, results and limits](benchmarks/private-guest-sessions.md),
ADR0041/PERF-054. The control clients are local inside the coordinator guest;
expert traffic crosses its virtual NIC/private switch, not a physical NIC.
Explicit `-ReuseDeploymentReport FAILED_REPORT` resumes only a terminated failed
campaign with both dedicated guests Off, using a new output directory and the
same identities/deployment root. Every existing file must match the current
source SHA256; mismatches stop recovery without overwrite. Only absent files
are copied, with per-file disk reserve checks. Omit this argument for a fresh
deployment; never launch recovery alongside an active supervisor. Earlier
failure evidence remains untouched. This is a harness option, not runtime retry.
This is the entry point, not a replacement for detailed instructions. Features
below are implemented unless explicitly marked proposed. Normal options start
only through the selected command/API; there is no automatic public enrollment,
background contribution or inference listener. Default local execution is CPU,
reference f32. No option promises a latency improvement. All measured costs and
regressions are indexed in [performance-index.md](benchmarks/performance-index.md).
Repeated three-user load is a separate optional Windows/PowerShell7 experiment:
`benchmarks/session-load.ps1 -Source VERIFIED_FIXTURE -Catalog VERIFIED_CATALOG -ExpertTransport tls|persistent|quic -Rounds 3 -Output NEW_IGNORED_DIRECTORY`.
Rounds1..3(default3), transport tls(default); existing release model-generation
examples/mesh-peer identity binary and verified bundles required. The harness
always enables parallel expert groups. Disable by not invoking it. New raw
serve-load profiles admit3contexts/2MiB K/V/3queued/256sockets/600s, and4096TLS
or16persistent/QUIC expert connections; regular serve defaults are unchanged.
The new load client checks1..3rounds,0..1500ms delay and1..10000sequence base.
Optional session_rpc construction now reserves a bounded backend dispatch trace
with anonymous owner ordinals and queue/backend timings; no prompts/certificates/
paths/endpoints recorded and observer overhead unmeasured. Existing trust,
nonpreemptible timeout and activation privacy limits apply. Up to4000nominal200ms
working-set/private-memory samples, owned-child540s supervisor and retained logs
add observation/storage cost. The fixed two-step context resets and same-host
memory/throughput limits are explicit; this is not longer-context chat or cloud
provisioning. No installation/VM/driver/network changes. [Guide](benchmarks/repeated-session-load.md),
ADR0040/PERF-053 cover exact syntax, sampling/correlation, defaults, failure and
cleanup boundaries; the standard-library Python analyzer is benchmark-only.
Bounded expert groups are opt-in Rust APIs (`execute_sparse_grouped`,
`grouped_workspace_extra`, `DecoderStackSession::grouped_workspace_bytes`,
`DecoderStackSession::append_grouped_with`, `SessionPool::append_grouped_with`).
The provider receives sorted selected IDs; it owns concurrency/resource bounds.
The library admits extra group payload and validates count/shape/finiteness,
retaining deterministic aggregation and transactional K/V. It starts no threads
or network by itself. Default scalar APIs remain unchanged.
The existing Windows/PowerShell7 `benchmarks/session-service.ps1` adds
`-ParallelExperts` (off by default, requires `-Catalog` and release model-generation
examples). It selects one local and one scoped remote lane for the fixed top8
trace; `-ExpertTransport tls|persistent|quic` still applies. Omit the switch to
disable. Raw server syntax appends `parallel` after all remote arguments.
No download/VM/driver/firewall/cloud changes; existing trust/privacy/cache limits
apply. Extra result payload, helper-thread stack and overlapping provider
workspace affect memory; no OS cap or kernel preemption. Returned errors join
started work and discard the failed context; no automatic retry/fallback.
[Guide and measurements](benchmarks/parallel-expert-groups.md), ADR0039/PERF-052
record exact bounds, failures, timing overlap and same-host limitations.
Authenticated session control is an opt-in `mesh_peer::session_rpc` library under
`real-model`; it never starts automatically. The fixed real-model endpoint is
`cargo build -p mesh-peer --example session-service --features model-generation --release --locked`.
Run `benchmarks/session-service.ps1 -Source VERIFIED_FIXTURE -Output NEW_IGNORED_DIRECTORY`
on Windows/PowerShell7 with existing release binaries. No new download, VM,
driver/firewall or cloud changes. Disable by omitting the API/example/features.
Separate TLS1.3 ALPN/leaf pins, bounded workers/FIFO, owner-bound context/request
sequences, status/cancel and idle leases apply. Two contexts share the local CPU
model. Optional remote expert dispatch is now available through the additional
`-Catalog VERIFIED_CATALOG -ExpertTransport tls|persistent|quic` harness arguments
(default transport `tls`, absent catalog keeps all experts local). Build the
`full-model-peer` release example with the same `model-generation` feature first.
Only loopback is accepted in this experiment; both sessions share one expert
connection owner, so persistent/QUIC remain safe with the existing sequential
worker. No parallel expert or arbitrary-prompt support is implied. A separate
420MiB worker cache is added to the coordinator's840MiB provider cache; measured
resident memory also includes dense weights/temporary buffers. Activations leave
the coordinator and are visible to the explicitly pinned worker. Errors have no
automatic local fallback or retry and cancel the failed context. The harness
stops only its owned expert process to verify loss, retaining logs/identities;
it installs nothing and changes no VM or network settings. Omit `-Catalog` to
disable dispatch. See [exact syntax and evidence](benchmarks/shared-remote-experts.md),
ADR0038/PERF-051. Arbitrary prompts remain unimplemented.
Pool paused admission/pause/resume retain K/V budget while removing idle work
from ready ordering. Resource limits, exact raw example syntax, privacy and
nonpreemptible timeout boundaries are in [the guide](benchmarks/authenticated-sessions.md),
ADR0037/PERF-050. Default peer expert protocol and ordinary CLI stay unchanged.
Bounded shared sessions: opt-in library `mesh_model::SessionPool::new(stack,
max_sessions, cache_budget)` borrows weights and admits1..64active ready sessions
under an aggregate K/V payload budget. Unused by normal CLI/peer defaults;
disable by not constructing it. Exactly one token attempt per ready turn;
returned errors rotate the turn without committing K/V. Explicit removal frees
cache reservation. No background worker, preemption, OS quota, idle-chat handling
or network admission. Caller owns provider/head/scratch limits and readiness.
The CPU experiment is `cargo run -p mesh-model --example shared-sessions --features text-tokenizer --release --locked -- ORACLE_DIRECTORY shared|isolated USERS`;
one or two users only. Windows PowerShell7 harness `benchmarks/shared-sessions.ps1`
requires the release binary, verified prior local fixture and new ignored output;
`-Trials 1..4` defaults2rotated pairs. No downloads or infrastructure changes.
Resource, privacy/cache-timing, error and fairness boundaries plus exact activation
are documented in [the guide](benchmarks/shared-sessions.md), ADR0036/PERF-049.
Bounded full-model feedback and process adapters are development-only options:
`cargo run -p mesh-model --example compare-generation --features text-tokenizer --release --locked -- ORACLE_DIRECTORY`
and `cargo build -p mesh-peer --example full-model-peer --features model-generation --release --locked`.
`model-generation` implies `real-model` plus `mesh-model/text-tokenizer`; absent
by default. Omit these commands/features to disable. The fixed trace has two
greedy predictions with one actual feedback token,16layers and position-one
K/V attention. It is not arbitrary-text/chat generation. The Python preparer
requires existing development PyTorch/tokenizers, Windows curl, verified prior
fixtures, bounded disk/network and same-volume hard links. Rust requires only
verified local bundles and adequate RAM. See [exact preparation and invocation](benchmarks/autoregressive-model.md).
The process harness requires PowerShell7/release binaries, creates private
local certificate identities and binds loopback; it changes no VM/firewall/driver.
`-Transport tls|persistent|quic` selects per-call/session TLS or QUIC, default
persistent. `-Users 1|2` defaults1; two users require `tls` because current
persistent/QUIC laboratory servers serialize connections. This does not supply
fair admission, global quotas or public participation. Dense/local expert and
remote cache budgets are separate; raw activations/logits/identities remain
ignored. Remote operators see intermediate activations. Exact bounds, sampled
Windows working-set accounting, numerical thresholds,10-second I/O deadlines,
rollback boundaries and experiment limits are documented in ADR0035/PERF-048.
Full-depth selected-weight prefill is a development-only example, explicitly
`cargo run -p mesh-model --example compare-full-prefill --features text-tokenizer --release --locked -- ORACLE_DIRECTORY`.
Default absent; omit the command/feature to disable. It runs all16actual OLMoE
layers on a fixed one-token prompt and checks the first greedy prediction, not
a feedback/chat loop or arbitrary-prompt loader. Trusted prepared bundles,
native tokenizer feature and enough RAM for dense weights plus the840MiB cache
are required; Rust execution needs no Python/network/admin/guest/GPU/cloud.
Prepare via `benchmarks/olmoe-full-prefill-oracle.py` with explicit `--natural`,
`--stack`, `--head`, `--output`, `--tokenizers-path` directories as documented in
[the full-prefill guide](benchmarks/full-prefill.md). Uses existing Python/
PyTorch/tokenizers0.22.1 and curl.exe/HTTPS;6GiB initial free disk, at most2GiB
verified downloaded bytes and3concurrent ranges with a1GiB free-space floor.
Verified prior bundles are hard-linked on the same volume, so do not mutate
shared files in place. Raw range files, headers, activations/logits remain
ignored; generic prompt/test logic is public. These arrays are sensitive RAM
data and payload budgets do not cap parser/allocator/RSS.
Optional `--resume` reuses verified data only after the old process exits;
never run two instances for the same directory. Optional `--offline` requires
`--resume` and rejects any unavailable/unverified cached range instead of HTTP.
Omit `--resume` for a new directory, `--offline` to permit bounded downloads;
invalid identity/limits reject. The shared development range function optionally
accepts a canonical `record_filename` (default `downloads.json`) for isolated
per-request journals; its existing callers keep defaults. Requests/journal
budgets include in-flight transfers and successful bodies; raw partial failures
and duplicate local copies are separate disk/network costs. No automatic retry,
production downloader or peer filesystem API is added. Offline fake-response
journal tests run in CI, with temporary files confined to ignored `target`.
Optional `--diagnostics NEW_LOCAL_JSON_FILE` writes sensitive native hidden/
logit arrays with create-new semantics; absent by default. Keep output ignored.
`benchmarks/olmoe-full-roundoff.py --source SOURCE --diagnostics FILE --output NEW_JSON`
is a separate development-only PyTorch/F64-head diagnostic with additional
roughly786MiB F64 matrix allocation. Omit commands/flag to disable. It isolates
upstream hidden-state and head-reduction error, not a F64 whole-model oracle.
Full-depth final logits use1e-4+2e-4*abs(ref); intermediate/old component criteria
remain2e-5+2e-4*abs(ref). Initial stricter failures and old violation counts are
retained alongside diagnostics; no numerical kernel/output is changed to match.
Native limits:2GiB dense-weight payload,840MiB expert cache,16MiB stack scratch,
1MiB K/V,4MiB head scratch; source/decoder/caller/metadata/RSS are additional as
specified in the guide. All-layer, full-stack/cached and downstream-error/retry
comparisons check numerical outputs and positions. Position zero has one key
and identity RoPE; longer-prefix/full-model decoding and distributed execution
remain unverified. [ADR0034](adr/0034-full-model-selected-prefill.md), PERF-047.
Native tokenization is opt-in with `mesh-model` feature `text-tokenizer`, off by
default. Activate via `cargo run -p mesh-model --example compare-tokenizer --features text-tokenizer --release --locked -- ORACLE_DIRECTORY`,
or explicitly call `TextTokenizer::open`/`from_bytes` with a trusted SHA256 and
`TokenizerLimits`. Omit feature/calls to disable; no normal CLI/peer change.
Requires no runtime Python/network/admin/guest; fixture preparation optionally
uses Python tokenizers0.22.1. This adds the pinned Rust tokenizers crate and42
locked packages only to the optional graph, with `fancy-regex` and dependency
defaults disabled. Only deterministic BPE is supported; source padding/truncation
and dropout reject. Add/skip specials are explicit; no implicit chat/BOS/EOS.
Limits: trusted JSON8MiB; configurable input1..65536bytes, tokens1..4096,
decoded bytes1..262144, model rows1..1048576. Input bytes and decode IDs/count are
checked first; encoded length/decoded bytes reject after library work and never
silently truncate. Parser/model/scratch/RSS are not capped. BPE result caching
is disabled; caller text/IDs still occupy sensitive RAM. Only local trusted
configs, not peer-supplied definitions. Registered tokenizer IDs can be fewer
than output rows; unregistered IDs reject. Drop the object to release ownership,
without secure-erasure or immediate-RSS claims. Four optional tests and actual
Python/Rust parity pass; no complete-model loading/generation. Exact commands,
resources and evidence: [guide](benchmarks/native-tokenizer.md),
[ADR0033](adr/0033-native-bpe-tokenizer.md), PERF-046.
The separate default-dependency development example
`cargo run -p mesh-model --example plan-olmoe --release --locked -- TRUSTED_SOURCE_DIRECTORY RAM_MIB FREE_DISK_MIB`
reads bounded local config/index metadata and reports explicit capacity estimates;
omit it to disable. It needs no tokenizer feature, weights, network or special
privileges. Its layout is deliberately OLMoE-specific, checked against source
index counts; it is not a model-agnostic loader, resource reservation, process-RSS
measurement or implemented SSD execution path. Inputs are trusted metadata and
caller-reported budgets/free space. Overflow/unsupported layouts reject; a
capacity shortfall reports `ram_admitted:false` or `disk_admitted:false`. Full-source disk staging differs
from bounded selected-weight fixtures/partitioned storage. See the same guide.
First-layer prefill is a library/development option, disabled by not calling
`gather_embeddings`, `RmsNorm`, `CausalAttention`, `add_residual` or
`Checkpoint::vector`. It adds no Cargo feature, listener, Python dependency or
default CLI change. CPU reference only, batch one,1..128 tokens, ordinary
split-half RoPE, MHA/GQA, per-call payload budgets; inputs/weights/RSS excluded.
`cargo run -p mesh-model --release --example compare-first-layer --locked -- ORACLE_DIRECTORY`
opts into a local checkpoint/JSON comparison (at most32 tokens in that example).
The optional Windows development extractor
`python benchmarks/olmoe-natural-oracle.py --output NEW_DIRECTORY --reuse VERIFIED_SPARSE_DIRECTORY --tokenizers-path PACKAGE_DIRECTORY`
requires curl.exe, existing PyTorch CPU and pinned tokenizers0.22.1; omit the
package-path option when installed in the selected development environment.
It downloads exact HTTPS ranges for selected real embeddings/attention/experts,
reuses only checksum-matching local bundles, and stores text activations/weights
and redirect headers locally. Do not publish captures or use network manifests
as trusted inputs. Disable by not running it; files remain until managed cleanup.
No KV cache, general tokenizer API or generation is included.
[Limits, executed comparison and reproduction](benchmarks/olmoe-natural.md),
[ADR0027](adr/0027-bounded-first-layer-prefill.md).
Incremental attention is library-only: explicit `CausalAttention::session` then
`AttentionSession::append`, disabled by not constructing a session. No Cargo
feature, background worker, persistence or listener. CPU F32, one immutable
borrowed layer,1..4096 context capacity within configured bounds,1..128 rows
per append; separate persistent-cache and transient-workspace payload budgets,
not RSS limits. Reset clears used cells logically and retains allocation; drop
releases buffers. Concurrent requests need separate sessions/admission. Errors
do not commit K/V; full contexts reject new input without automatic eviction.
The development `compare-first-layer` example opts in with trailing `--kv-check`;
omit it for the original full-sequence path. It requires existing local trusted
natural oracle/weights, runs three cached/repeated-prefix comparisons and uses
cached-path inputs for real experts. No new download, Python dependency, user
text transmission, mesh-cli switch or generation. Cached activations remain in
RAM; normal process-memory privacy limitations apply. See
[activation, measured results and exclusions](benchmarks/kv-attention.md) and
[ADR0028](adr/0028-bounded-kv-attention-sessions.md).
The opt-in library API `mesh_model::{DecoderStack, DecoderStackSession}` composes
1..32 layers and adds no build feature, CLI default or networking dependency.
Construct a stack explicitly, then call `forward`, or `session(capacity,
aggregate_cache_budget)` and `append(input, aggregate_scratch_budget, provider)`.
The provider receives `(layer_index, expert_id, input)`. Skip these calls to
leave the ordinary synthetic CLI unchanged; `reset` logically clears sessions
while retaining buffers. Capacity is checked against every layer before any
K/V allocation. Returned errors preserve all caches; provider side effects and
process termination are outside the guarantee. Conservative transient sums
exclude persistent K/V, weights, input, provider allocations and RSS.
Development activation: run `benchmarks/olmoe-stack-oracle.py` with explicit
`--natural`, `--layer`, `--output` directories, then the `compare-decoder-stack`
Cargo example. No option is enabled by default. Omit both commands to disable.
Preparation requires trusted prior fixtures, Python/PyTorch, HTTPS and at least
2GiB free; new downloads are capped at384MiB. Weights, activations and redirect
headers remain ignored; intermediate activations are privacy-sensitive. The
Rust comparison itself needs no Python, guest, cloud or admin privilege.
Executed full/tokenwise/mixed checks use distinct real layers and test a failed
last-layer provider plus explicit retry; seven synthetic tests cover additional
fault/admission/reset cases. No full generation, distributed stack or measured
RSS guarantee. [Reproduction/limits](benchmarks/decoder-stack.md),
[ADR0030](adr/0030-transactional-decoder-stack.md), PERF-043.
Output-head reference is an explicit library API: construct
`mesh_engine::OutputHead::new(norm, weights)`, then call
`forward(input, head_workspace_budget)`. Disabled by not invoking it; no build
feature, CLI default or listener. F32 CPU, vocabulary-by-hidden weights,
1..128rows and normalized/logit payload admission; input/weights/RSS excluded.
For cache-safe downstream work, call `DecoderStackSession::append_with` with a
fallible final callback instead of performing the head after ordinary `append`.
Callback memory is separately admitted and additional to stack workspace;
returned errors preserve K/V but not provider/cache side effects. No automatic
replay, output softmax, tokenizer, sampling or secure memory erasure.
Development activation: `python benchmarks/olmoe-head-oracle.py --source STACK_DIRECTORY --output NEW_DIRECTORY`,
then `compare-decoder-stack STACK_DIRECTORY --head-check HEAD_DIRECTORY` through
Cargo as documented in the [head guide](benchmarks/output-head.md). Default absent;
omit the option to disable, and do not combine with `--cache-bench` (rejected).
Preparation needs Python/PyTorch, HTTPS/curl.exe,2GiB free; capped224MiB downloads
and bounded16MiB ranges. Rust run needs no Python/admin/guest/network and retains
393MiB head matrix plus840MiB decoded expert cache; raw source/JSON/K/V/attention/
allocator/RSS are additional. No runtime cache default change. Raw activations,
logits, weights and response headers remain ignored/private; RAM remains sensitive.
All50,304 logits per token are checked against PyTorch on a2of16-layer diagnostic
network, including failed-head rollback/retry. This is not full-model prediction
or generation. [ADR0032](adr/0032-bounded-output-head.md), PERF-045.
The same `compare-decoder-stack ORACLE_DIRECTORY` development example accepts
optional trailing `--cache-bench` (default absent). It replaces the ordinary
three-mode/fault comparison with a fixed four-trial rotated streamed/LRU test;
omit it to restore the default. Unknown/extra arguments reject. Existing trusted
two-layer fixtures and sufficient RAM for up to840MiB decoded expert payload
are required; no new download, Python, driver, admin or network. It adds no
production flag/dependency. Fixed2/8/35-entry caches retain immutable verified
snapshots across an identical three-token replay; fresh K/V per phase. Dropping
the cache/process releases ownership, with no immediate RSS or secure-erasure
promise. Inputs/activations/weights are sensitive RAM data; raw fixture files
stay ignored. Budgets exclude source, attention, K/V and RSS. Small caches can
thrash. [Exact activation, accounting and measured outcomes](benchmarks/decoder-cache.md),
[ADR0031](adr/0031-decoder-provider-cache-experiment.md), PERF-044. Whole-model
generation, varied prompts and physical capacity gains remain unverified.
Complete pre-norm MoE layer execution is library-only: explicit
`mesh_model::{DecoderLayer, DecoderSession}` with a caller-supplied expert
provider. Disable by not invoking it; no Cargo feature, listener or normal CLI
change. CPU reference, inherited1..128-row chunks/4096-position cache ceiling,
explicit scratch and persistent-cache payload budgets; input/weights/provider
memory and RSS excluded. `AttentionSession::append_with` optionally defers K/V
commit until downstream completion succeeds. Provider side effects are not
undone/replayed; use the stack API above for several-layer cache transactionality.
Reset logically
clears cache and retains allocation; no secure erasure or persistence.
Development activation:
`python benchmarks/olmoe-layer-oracle.py --source NATURAL_ORACLE --reuse SPARSE_ORACLE --output NEW_DIRECTORY`,
then `cargo run -p mesh-model --release --example compare-decoder-layer --locked -- NEW_DIRECTORY`.
`--reuse` is optional; omit when no earlier sparse directory is available. The
extractor needs existing Python/PyTorch CPU and Windows curl.exe, reuses verified
local data and downloads missing expert ranges only (384MiB new-weight ceiling).
Model subsets, raw activations and redirect headers remain ignored/private;
normal runtime has no Python dependency. Stop using the API/example to disable;
created artifacts remain until managed cleanup. No complete model/head/tokenizer,
generation, VM or cloud provisioning. [Executed scope and privacy/memory limits](benchmarks/complete-layer.md),
[ADR0029](adr/0029-complete-moe-layer.md).
Saved real-guest validation accepts optional `-WorkloadPath FIXTURE_JSON` on
`benchmarks/summarize-real-hyperv-peers.ps1` for text-derived route inventories;
omitting it retains the historical artificial-input expectations. It only reads
saved evidence and writes the explicit summary path, never starts a VM. The
fixture records route IDs and oracle SHA256, not prompt activations or weights.
The active guest harness selects its missing-weight probe from the first
sample's actual even expert routes; it restores that owned file afterward.
External Windows benchmark harnesses require explicit `-ComputerName`,
`-ServerAddress`, `-ClientAddress` and in-memory `-Credential`; the path probe
requires `-Address`. The remoting restore helper also requires an explicit
`-ServerAddress` and remains dry-run unless `-Apply`. Documentation endpoints
are pseudonyms, not defaults or live targets. See [metadata policy](benchmarks/metadata-privacy.md).
|Feature/scope|Default and exact activation|Prerequisites, effects and limits|Details/evidence|
|---|---|---|---|
|Real expert peer, library/development example|Off: package feature `real-model`. Build `cargo build -p mesh-peer --release --features real-model --example real-peer`; run `real-peer ROOT IDENTITY_DIR TRUST_CERT serve\|check ADDRESS even\|odd [tls\|quic]`. TLS default; explicit `quic` at both ends. Library: `Peer::with_real_experts`. Disable by stopping owned processes/rebuilding without feature; files remain.|CPU reference, validated local catalog/router/partial expert files, pinned mutual authentication. Source 32 MiB/cache 96 MiB, top-k <=16; payload excludes RSS/source/router/workspace/network buffers. QUIC also binds requester UDP. Activations visible to peer. Synthetic CLI/discovery unchanged; no text generation/automatic trust. Both transports tested between Windows processes and dedicated guests; physical LAN unverified. Python only in development harnesses.|[ADR0026](adr/0026-real-expert-peer-catalog.md), [TLS baseline](benchmarks/real-peers.md), [QUIC/defaults/reproduction/faults](benchmarks/real-transports.md)|
|Decoded real-expert LRU, library/example only|Explicit `GatedExpertCache::new(payload_budget,max_entries)` and `get_or_load`; comparator `--cache-mib N` default0/off, max512; `--repeats N` default1,1..16. Omit flags or use0 to disable example caching; drop library cache to release weights.|Core accepts generic gated experts, bounded1..1024entries and expected decoded reservation. Borrowed immutable weights, no escaped handles. Hits reuse verified snapshots without disk recheck; new content/selection keys miss. Source buffers/RSS/metadata/workspace excluded; single owner, no async/shared cache. Example specializes24MiB OLMoE experts. Synthetic cache/default unchanged; explicit real-model peer integration is listed above.|[ADR0025](adr/0025-decoded-real-expert-cache.md), [measured tradeoffs](benchmarks/olmoe-cache.md)|
|Real decoded-cache benchmark, development only|Build release `compare-sparse-block`, then `python benchmarks/olmoe-cache.py --oracle-directory DIRECTORY --output NEW_DIRECTORY`|Existing ignored real-weight oracle, Windows binary and standard-library Python; no network/PyTorch. Nine rotated fresh processes,4repeats each,60s watchdog/process; records raw timings/metrics and checks every output. Retains96MiB thrashing/regression as well as336MiB warm benefit on artificial trace. No natural-token or full-model claim.|[Exact commands/results](benchmarks/olmoe-cache.md)|
|Provider-backed sparse FFN, library only|Explicit `mesh_model::execute_sparse` with router, top-k, normalization, workspace limit and provider callback. No CLI/default dispatch change; deactivate by not calling.|Routes only selected experts, aggregates sequentially in ascending expert ID, rejects failed/malformed/nonfinite output, no retry/partial success. Workspace counts vectors plus one conforming provider result, excluding provider weights/workspace/RSS; provider must enforce its own admission.|[ADR0024](adr/0024-provider-backed-sparse-aggregation.md)|
|Real top8 streaming/fault comparison, development only|`python benchmarks/olmoe-sparse-oracle.py --output NEW_DIRECTORY`; `cargo run -p mesh-model --example compare-sparse-block --release -- DIRECTORY`; faults: `python benchmarks/olmoe-sparse-faults.py --oracle-directory DIRECTORY --output NEW_DIRECTORY`|Windows curl.exe/Python/PyTorch CPU only for extraction; faults need stdlib Python and built Rust example. About177MB response payload, retained raw slices plus bundles use more disk. Fixed licensed revision; two artificial inputs,14experts. Rust streams local32MiB-bounded source/decoded files, SHA256 checked,1MiB workspace; no decoded cache/mmap/network serving. Copies preserve originals; faults have10s watchdog. Keep data/headers ignored.|[Results and exact reproduction](benchmarks/olmoe-sparse.md)|
|Real matrix import, library/development examples|Explicit `mesh_model::Checkpoint::open` plus `matrices`; no mesh-cli switch. `cargo run -p mesh-model --example compare-checkpoint --release -- BUNDLE SHA256 ORACLE_JSON`; deactivate by not invoking the API/example.|Rust importer uses local files, source limit<=256MiB, header<=1MiB, <=1024tensors, <=16selected unique positive rank-two F32/BF16 matrices and explicit decoded-payload budget. No network/background work. Separate source+decoded limits exclude parser metadata/RSS and previous caller allocations. Normal peer CLI remains synthetic; opt-in real-model API/example is listed above.|[ADR0023](adr/0023-bounded-checkpoint-matrices.md), [real results](benchmarks/olmoe-expert.md)|
|OLMoE range extraction/PyTorch oracle, development only|Explicit `python benchmarks/olmoe-expert-oracle.py --output NEW_DIRECTORY`; no Cargo feature and no default download. Disable by not running.|Windows curl.exe and existing Python/PyTorch CPU; public authenticated HTTPS ranges, fixed model revision, about13MB download. Writes model subset, oracle and redirect headers locally; output directory must be new. Keep artifacts ignored/private. No full model, natural-token activation or generation test. Production runtime needs no Python.|[Reproduction and limits](benchmarks/olmoe-expert.md)|
|Gated expert/router reference, library/example only|Existing CLI remains synthetic ReLU. Explicit `mesh_engine::gated::{GatedExpert, route}`; demo `cargo run -p mesh-engine --example gated-oracle`; do not call these APIs to deactivate|CPU f32 weights, explicit workspace payload budget, full or selected softmax policy. No new Cargo feature/dependency, listener, activation transmission or background work. Hand-authored fixture only; no checkpoint or distributed gated support. Weight allocations and RSS excluded from workspace budget.|[ADR0022](adr/0022-gated-expert-reference.md)|
|CPU backend, mesh-cli|`--backend reference`; select `--backend blocked` or `--backend matrix`|CPU, f32 synthetic model; matrix packing uses extra RAM beyond payload budget. Different shapes can regress.|[Backend research](research/inference-backends.md), [cost index](benchmarks/performance-index.md)|
|SSD expert cache, CLI/peer|Ordinary synthetic model is in memory. Explicit `prepare-cache`, `run-cached`, `bench-cached`, `trace-cached`; peer `--cache-dir STORE`|New store for preparation; valid existing manifest/files for execution. Cache/router/disk budgets are payload limits, not RSS. Partial stores fail when missing expert is requested; no regeneration fallback.|[Cache](architecture/expert-cache.md), [cached peers](architecture/cached-peers.md), [partial stores](adr/0017-partial-stores-and-trace-oracle.md)|
|Authenticated remote transport|Plaintext is loopback-only. Provide all `--tls-cert`, `--tls-key`, `--trust-cert` flags for nonlocal TCP/mTLS|Explicit identity/trust; no automatic trust from discovery. Activations leave the requesting host. Do not expose plaintext on a real network.|[TLS](architecture/authenticated-transport.md), [LAN procedure](benchmarks/lan-peer.md)|
|Persistent TCP/TLS|One request/connection normally. Add `--persistent` to both requester and provider|Sequential sessions,256requests/60s maximum reuse age, shorter idle deadlines. Errors discard stream, never replay. Expiry checked on use; not a background cleanup timer.|[Session lifecycle](architecture/persistent-sessions.md), [measurement](benchmarks/persistent-sessions.md)|
|Experimental QUIC|TCP by default. `--quic` on both peers, all TLS flags|Mutual TLS, UDP endpoint on requester too; incompatible with `--persistent`. Setup/steady-state tradeoffs mixed; not a guaranteed faster transport. Managed `node` service still TCP/TLS.|[QUIC](architecture/quic.md), [routed comparison](benchmarks/routed-transports.md)|
|DHT/unified node laboratory|No discovery implicitly started. Explicit `init-node`, `dht-node`, `dht-lookup`, `dht-infer`, or `node`|Loopback-only finite catalog, stable keys, explicit certificates. `node` offering defaults `none`; choose `--provide all/even/odd` explicitly. Not public P2P/Internet deployment.|[Discovery](architecture/discovery.md), [unified node](architecture/unified-node.md)|
|Replica trust/selection|Explicit trusted partner(s); repeat `--trusted-cert` in supported discovery/node commands, max8 distinct leaves|At most4 candidates, metadata selection before execution, no inference replay/failover after dispatch. Several providers are not scheduled together.|[Replica policy](architecture/replica-selection.md)|
|Discovery short circuit|`dht-infer --discovery-mode full`; choose `--discovery-mode early`|May choose a lower-priority already-arrived provider. Verification/trust/lease gates remain. Early timers overlap; compare request/command wall, not sum of phases.|[Early discovery](adr/0012-incremental-verified-discovery.md), [measurement](benchmarks/early-discovery.md)|
|Replica health cache|`dht-infer --health-cache on`; explicit `--health-cache off` disables|Bounded metadata suppression/TTL, not verified useful contribution or execution-result caching.|[Health measurements](benchmarks/replica-health.md)|
|Cost-aware/adaptive scheduling, experimental API/benchmarks|Normal placement unchanged. Explicit `bench-schedule`, `bench-adaptive`, `bench-refresh` and corresponding APIs|One local/one remote lane, bounded calibration/TTL/margins. Normal inference does not automatically probe unused peers. Refresh costs separately counted.|[Scheduler](benchmarks/scheduler.md), [online estimates](benchmarks/online-estimates.md), [refresh](benchmarks/bounded-refresh.md)|
|Bounded refresh policy, benchmark/API|Off; `bench-refresh --refresh-policy`|Additional verified remote work, admitted attempts/wall budget, failed attempts consume budget. No background discovery economy.|[Policy costs](benchmarks/refresh-policy.md)|
|Metadata reuse/expert grouping, experimental API/benchmark|Normal dispatch unchanged; `bench-roundtrips`; provider must use `serve --expert-batches` to admit groups|Metadata age<=30s, groups2..16, returned floats<=65536, sequential server work, no retry/fallback. Not CPU tensor batching or automatic scheduler batching.|[ADR0018](adr/0018-bounded-metadata-and-expert-batches.md), [measurement](benchmarks/roundtrips.md)|
|CPU workspace/fusion, library/benchmark only|Owned inference default. Explicit `Model::infer_into`, `InferenceWorkspace`, Buffered/Fused modes|No ordinary CLI fusion flag. Per-concurrent-call workspace/budget; borrowed output. Matrix packing still allocates. Latency mixed including regressions.|[ADR0019](adr/0019-caller-owned-cpu-workspaces.md), [measurement](benchmarks/cpu-workspace.md)|
|Allocation instrumentation, examples only|Off. Package feature `bench-allocation-metrics` for mesh-engine workspace-bench or mesh-protocol codec-bench|Counting allocator is example-only, not production allocator. Do not compare instrumented timings. Counts/bytes not live memory or RSS.|[CPU method](benchmarks/cpu-workspace.md), [codec method](benchmarks/reduced-copy-codec.md)|
|Windows runtime ETW|Off at build and runtime. `cargo build -p mesh-peer --release --features windows-etw`; leading `--etw [--etw-sample-every N]` plus external controller|Windows only; default16per operation, N1..1000000. Unsupported builds reject. INFO text suppressed with flag; WARN/ERROR and stdout JSON retained. Metadata/timing still sensitive; no prompts/tensor values. Diagnostic overhead can regress.|[Exact commands/schema/lifecycle](architecture/windows-etw-runtime.md), [ADR0021](adr/0021-opt-in-runtime-etw.md), [real process measurements](benchmarks/runtime-etw.md)|
Disable explicit options by omitting their flags or not invoking the relevant API/
benchmark, except health cache whose explicit disable is `--health-cache off`.
For ETW, stop only your own collector, stop/restart CLI without --etw and rebuild
without windows-etw if removing the dependency. Guard drops on command completion;
it does not control external collectors. Cache/identity files created explicitly
remain until managed cleanup; omitting a flag does not delete stored data. Detailed
guides define safe cleanup and limits.
Single-buffer encoding and bounded session scratch are now normal implementation
details, **not** optional CLI flags. Persistent transport opt-in still controls
whether client sessions are reused. See [codec boundaries](adr/0020-single-buffer-v2-codec.md).
An opt-in [dedicated Hyper-V lab](benchmarks/hyperv-lab.md) has a provisioning
script and [executed two-Windows11-guest evidence](benchmarks/windows11-two-guests.md):
120exact outputs and six bounded connection/handshake faults. XDP is untested.
It requires elevation and installation media; creates two new4GiB/2vCPU guests,
dynamic64GiB disks and a new private switch only when explicitly run. Defaults
to Windows11 with vTPM/SecureBoot, does not start guests unless `-Start` is passed;
`-WhatIf` previews. Separate one-shot Windows11 Evaluation setup can download,
verify media, deploy a shared base/two differencing guests and run TLS/QUIC tests.
Guest installation and ordinary/fault test completion are now verified;
independent audit confirms no temporary fault resources and both guests Off.
An advanced recovery helper can boot the owned base in a temporary networkless
WinPE VM after pre-guest boot-file failure; its ownership checks,4GiB RAM,
600s deadline, retained disks/logs and passed-result requirement are in the lab
guide. It does not unload host registry hives or change security policy.
Advanced console diagnostics read only a VM recorded by the lab manifest; the
explicit WinPE keyboard fallback targets only its owned networkless repair VM.
These are laboratory scripts, not runtime features; screenshots can contain
guest data and remain local. See the lab guide for exact usage and limitations.
Fresh Windows client deployment also has an explicit, guest-only VC runtime
installer/recovery helper; it verifies Microsoft's package signature/hash and
records versions. This is a prerequisite for this dynamically linked artifact,
not network acceleration, host installation or a Windows Server dependency.
The runtime-test recovery supervisor has an explicit `-FaultsOnly` mode to reuse
six passed ordinary comparisons and rerun just the bounded failure campaign.
Existing setup can be resumed only with matching binary/address/firewall
configuration; earlier reports and complete private identities are preserved.
The evidence summary script validates saved JSONL/fault/audit data without VM
access; the audit helper optionally shuts down only recorded owned guests with
`-Shutdown`. Baseline rules/disks/keys stay for reuse; see exact guide commands.
No XDP installed, no existing guests reused. See the guide for disable/removal,
disk growth, OS licensing, isolation and measurement limits.
Proposed, not implemented: production mapped-weight backend, Candle CPU adapter,
GPU execution, arbitrary-prompt full-checkpoint decoding, public P2P, desktop UI, and Windows XDP/
AF_XDP or RIO transport. ETW is telemetry, **not** eBPF/kernel bypass. A data-path
proposal does not imply installed drivers or an available runtime flag. See the
[Windows networking assessment](research/windows-network-datapath.md).
The existing real-model example also has an explicit guest campaign:
`benchmarks/test-real-hyperv-peers.ps1 -ManifestPath MANIFEST -SourceLab SOURCE -OutputDirectory NEW_DIRECTORY`.
It is off unless invoked, requires the owned Hyper-V lab/elevated owner and
prepared real bundles, starts/stops only dedicated guests, writes retained run
files and creates/removes a peer-restricted temporary guest TCP17881 rule.
No new synthetic-runtime option or driver; activations cross the private guest network.
The harness now selects `-Transport tls|quic`, default `tls`; QUIC uses a
peer-restricted temporary guest UDP rule and checks UDP endpoint cleanup instead
of TCP listeners. Both real-expert guest transports passed, with separate evidence
and no matched two-guest latency-improvement claim. See [QUIC results](benchmarks/real-transports.md).
Disable by not invoking; let active cleanup finish rather than interrupting it.
Shared host resources and decoded payload/RSS limits apply. See
[executed results, exact commands and remaining files](benchmarks/real-hyperv-peers.md).
The read-only evidence validator needs no VM/weights/admin and runs in CI.
XDP is authorized for a later dedicated-client experiment, not installed or
measured by this campaign; external Windows hosts and host drivers stay outside this work.
For any future option, update this index, CLI help and linked guide together:
scope/default, activation/deactivation, prerequisites, rejected combinations,
resource/privacy effects, executed validation versus pending experiments, and
measured improvements **and regressions**. Repository AGENTS.md enforces this rule.
### Catalog count-bound correction (PERF-086)
The completed cloud sweep hit the old 64-entry bound, so its configured 4 GiB
case did not reach 4 GiB resident payload. This observation is preserved and
must not be presented as a negative result for a true larger cache. Catalogs
now automatically derive count admission from registered descriptors/compiled
formats, with a 1024-entry maximum, keeping the explicit byte limit. No new
opt-in, integrity relaxation or default RAM increase. The driver exposes
`cache_entry_limit`; the lab helper rejects insufficient count admission.
Local regressions and the [corrected real-checkpoint capacity sweep](benchmarks/real-cache-corrected.md) pass. Measured performance is workload-specific; larger contribution RAM remains explicit.
### Reusable expert source allocation (PERF-087)
Enabled by default for every `RealCatalog` on supported Rust platforms, both F32
and original BF16. `set_source_buffer_reuse(false)` disables/drops scratch;
`true` starts a fresh reusable allocation. `source_buffer_capacity()` reports
retained bytes. Each catalog may retain up to its source byte limit plus allocator
overhead, separate from decoded-cache allowance/RSS; multi-catalog callers sum
these capacities. Every miss is still read/SHA256-verified/parsed/decoded; no
mapping, new persistent cache, integrity relaxation or numerical change.
Cloud-lab local dispatch additionally exposes `--source-buffer-reuse on|off`,
default on; duplicate/invalid/remote overrides fail before I/O. Both policy and
retained capacity appear in JSON. Ordinary production CLI does not expose it.
Local synthetic regression/benchmark results, reproducible examples, dev-only
crypto comparison prerequisites and pending real-model limits are documented in
[source-buffer reuse](benchmarks/source-buffer-reuse.md). The [matched real-model follow-up](benchmarks/source-buffer-cloud.md) now records
workload-specific performance, numerical checks and cleanup. Historical preparation
limits remain explicit; no general speedup or default contribution-RAM increase.
### Complete resident real-expert shards
Opt-in API/laboratory feature, not a default RAM reservation.
`RealCatalog::preload_resident` requires a fresh empty cache, sorted complete owned
inventory and sufficient decoded-payload bytes. It seals the exact backend and
experts after authenticated warmup/zero-input execution. Setup is separate from
model tokens. On failure discard the partially warmed catalog. Source scratch,
dense weights and other process memory remain outside the payload budget.
`Peer::with_resident_real_experts` uses the universal peer runtime with explicit
`ExpertPolicy`; legacy constructors retain their reference policy. Kernel reports
are controlled-lab observations, not attestation or verified contribution. This
does not enable background participation, public client-only access or listeners
without an explicit command. See [resident checks](benchmarks/resident-peer-local.md).
### Long resident runs and the colocated control (owned-cloud laboratory only)
Not a CLI capability and not enabled by default. The `resident-generate` example
accepts 1..32 predictions. Runs of four or fewer keep every logit; longer runs keep
the logits of the first four and the last step and always record the SHA-256 of
every step's little-endian f32 logits, so executions stay comparable bit for bit.
The owned-cloud job adapter adds `colocated_setup`/`colocated` (the same four-peer
software and sharding on one node, one CPU per process over the node's private
address; an equal-CPU control, not a single-process parallel mode) and `controls`
with an explicit `modes` list and `steps`. All require the `--cloud-lab` guards and
an owned Linux pilot node. Exclusions: no fallback to local execution for missing
owners, no change to the wire protocol or to model identity. See
[long-decode measurements](benchmarks/resident-cloud-long-decode.md).
### Dense projection threads (default behavior, nothing to select)
Not an option. With `faer-cpu`, `ProjectionKernel::Faer` splits large single-token dense projections
(at least 2^20 weights) by output rows across min(2, CPUs available to the process) scoped threads,
each running the sequential faer kernel; a one-CPU allowance runs the sequential kernel unchanged.
Available CPUs follow the affinity mask, cgroup quota or job-object limit. Results are bit-identical
to the sequential kernel; batched inputs, small matrices, the router, experts and aggregation run
unsplit. There is no CLI option or product environment variable; `ProjectionKernel::FaerThreads(1..=4)`
(`1` forces the sequential kernel) serves tests, benchmarks and attribution, and the owned-cloud
`resident-generate` example accepts the laboratory override `MESH_LAB_DENSE_THREADS` behind its
`--cloud-lab` guards. No background contribution or ordinary-PC CPU limit exists yet; foreground
slowdown on a busy desktop is unmeasured. Decision [ADR 0062](adr/0062-default-dense-projection-threads.md),
real resident pilot (two threads: -31% wall for 32 predictions, identical logits)
[PERF-093](benchmarks/dense-thread-resident.md) and the default validated at equal CPU allowance in
[PERF-094](benchmarks/default-dense-threads.md), local synthetic token pass
[PERF-092](benchmarks/dense-thread-scaling.md).
### Dense weights as original BF16 (owned-cloud example, nothing to select)
With `bf16-cpu`, `DenseWeights::Bf16` keeps the attention projections and the vocabulary head as the
original BF16 words with no F32 shadow copy (`CausalAttention::new_bf16`, `OutputHead::new_bf16`); the F32
constructors are unchanged. Projections use the BF16 dot kernel (AVX2/FMA when available), stream the weights
once for all tokens of a call and split large matrices across the default dense threads, with identical bits
for any thread count. The owned-cloud `resident-generate` example loads them as BF16 by default; the
laboratory override `MESH_LAB_DENSE_F32` (behind the `--cloud-lab` guards) widens them to F32 only to
attribute the gain, and no CLI option or product environment variable selects the format. BF16 arithmetic is
not bit-identical to the F32 path, so the independent F32 reference is the correctness gate. The router and the
embedding table stay F32 and the product CLI is synthetic and does not load these weights. Decision
[ADR 0063](adr/0063-bf16-dense-weights-in-the-resident-pilot.md), real resident pilot (-15.7% wall time at an
equal two-CPU allowance, identical tokens) [PERF-095](benchmarks/dense-bf16-weights.md).
### Expert threads (default behavior, nothing to select)
With `bf16-cpu`, a BF16 expert (`Bf16GatedExpert::execute`, `Bf16Tensor::project`) splits each projection of at
least 2^20 weights by output rows across min(2, CPUs available to the process) threads: the caller runs the first
chunk and a parked persistent helper thread, started on first use, the second. Available CPUs follow the affinity
mask or cgroup quota, so a one-CPU allowance runs the sequential kernel unchanged. Results are bit-identical for
any thread count; F32 reference experts run unsplit. There is no CLI option or product environment variable;
`execute_threads` and `project_threads` (1..=4) serve tests and benchmarks, and the owned-cloud examples accept the
laboratory override `MESH_LAB_EXPERT_THREADS` (set once per process, only on an owned Linux pilot node, with
`owner_cpus` in the adapter). The gain requires a second CPU at every owner that serves experts, so a contributor
granting two cores uses both while serving; the foreground slowdown on a busy desktop is unmeasured. Decision
[ADR 0064](adr/0064-default-expert-threads.md), real resident pilot (-18.4% wall time at an equal two-CPU
allowance, identical tokens and logits) [PERF-096](benchmarks/expert-threads.md), local synthetic scaling
[expert-thread-results.jsonl](benchmarks/expert-thread-results.jsonl).
Single-token dense BF16 projections hand their second chunk to the same helper instead of starting a scoped thread
per call ([ADR 0065](adr/0065-persistent-dense-row-hand-off.md), [PERF-097](benchmarks/dense-handoff.md): 1.4% on Linux
nodes); `MESH_LAB_DENSE_SCOPED` restores the scoped hand-off for attribution. Four expert threads gained a further
5.3% for four CPUs per owner and are not the default.
### Pipelined expert requests (default behavior, nothing to select)
The requests that a layer sends to one owner share one operation (`Transport::invoke_many`,
`Peer::execute_advertised_experts_with`); on a persistent TLS or plaintext connection two stay in flight, so the owner
starts the next expert without waiting for the next request. Other transports send them one at a time. The owner is
unchanged and any failure fails the whole operation without replay. The laboratory control `MESH_LAB_NO_PIPELINE` of the
owned-cloud example restores one request at a time for attribution. Decision
[ADR 0067](adr/0067-pipelined-expert-requests.md), real resident pilot (-5.2% to -6.6% wall time, identical tokens and
logits) [PERF-098](benchmarks/pipelined-requests.md).
### Row-sharded vocabulary head (default of distributed generation)
`Message::ProjectRows` asks a peer for the rows of a dense matrix that it holds (`DenseRows`, served by `Peer::handle`,
requested by `Peer::project_rows_with`); the reply is an ordinary `Output`. In distributed generation of the owned-cloud
example the vocabulary head is split into four equal row ranges: the session peer computes the first
(`OutputHead::forward_rows`) while the three owners compute theirs in parallel, and `GreedyModel::generate_with_head`
joins them, bit-identical to `OutputHead::forward`. Owners receive their quarter of the rows in their shard. A peer that
does not hold the rows, or returns another count, fails the step; rows are not advertised. The laboratory control
`MESH_LAB_LOCAL_HEAD` keeps the head on the session peer for comparison. Decision
[ADR 0066](adr/0066-row-sharded-dense-projections.md), real resident pilot (-6.8% to -8.2% wall time, identical logits)
[PERF-099](benchmarks/sharded-head.md).
### Lockstep batching of sessions (library and owned-cloud example)
`GreedyModel::generate_batch` generates up to 16 prompts together: every step advances each running session by one token,
so the dense projections and the vocabulary head read their weights once for all the rows, attention keeps one KV cache per
session (`CausalAttention::attend_next_tokens`; the caches are committed only after every layer succeeded) and the tokens
that chose the same expert run through it together (`Bf16GatedExpert::execute_tokens`, `TokenGroup`). Each session gives
the tokens and logits it gives alone (BF16 dense kernels; the F32 override is not held to that). Over the wire, a layer's
experts travel as `ExecuteTokens` and the head rows as `ProjectRowsTokens` (1-16 rows per request, split by the caller when
a reply would exceed a vector); a peer that does not know them fails the step, there is no capability bit. The example
`resident-batch-generate` (owned Linux pilot node only) runs a batch on the four-peer pilot and then each prompt alone on
the same peers, untimed, comparing tokens and per-step logit hashes. Decision [ADR 0072](adr/0072-lockstep-batching.md);
real four-peer pilot: each of 60 session-runs equals its prompt alone, 8 sessions make +46% tokens per second (+60% in
decode) while each session's token takes five times as long [PERF-105](benchmarks/lockstep-batching.md).
## Ring node: the message of a step in parts (benchmark example, 2026-11-26)
**Scope:** `nemotron-ring-node` (an example that needs the feature `real-model`), not a CLI capability. **Default:** off (1 part: the message whole). **On:** `--pieces 2` (1 to 4), or `"pieces": 2` in a scenario;
in code `UdpExchange::set_pieces`. **Off:** leave it out, or `--pieces 1`. **What it does:** a message of the 8-bit wire (`--wire q8`, the default) of up to 6,144 bytes (one or two rows of 2,688 values) goes in
that many parts of whole blocks, and each part of a butterfly step is forwarded to the next step as soon as it is summed. **Same bits and same tokens** as the whole message (tested: 2 to 16 nodes, the plain sum and
the group norm's, over channels and over the UDP links). **Interactions:** every node of the ring must be given the same value (a node that differs fails the step); it does nothing on the FP16 and 4-byte wires and
for longer messages (a prompt's pass); the swaps of a message in parts are not in the steps' log (`exchange_steps`); with datagrams of an Ethernet (1,436 bytes of payload) it sends no more datagrams than before,
in a private network with large datagrams it sends one more a step. **Resources and privacy:** no more memory or bytes of values; each part is sealed like any datagram. **Measured:** [PERF-239](benchmarks/performance-index.md)
(laptop) and [PERF-240](benchmarks/performance-index.md) (16 machines: **no clear gain**, -1 to +2 percent at an emulated 1 Gbit/s, +5 percent only with a switch and a 3 ms retransmission timer, on 3 passes); **not measured:** a real network, loss.
## Ring node: the links' window and acknowledgements (benchmark example, 2026-11-26)
**Scope:** `nemotron-ring-node` (example, feature `real-model`) and `UdpExchange` in code; not a CLI capability. **Default (since the owner's decision of 2026-11-26):** the node's datagrams are up to 1,436 bytes of payload
(`--datagram-bytes`; before: 60,000) and at up to 1,472 bytes the links keep 64 datagrams unacknowledged and acknowledge on their own every 16; above that size 8 and never, as before. **Change:** `--window N` (1 to 256),
`--ack-every N` (0 to 64; 0 off), or the scenario fields `window`, `ack_every`. **The way before:** `--window 8 --ack-every 0`. **What it does:** for the long messages of a prompt's pass. A window above 8 also asks the system for a 4 MB receive buffer (Linux
caps it). **Interactions:** give every node the same values; a larger window sends more again after a lost datagram. **Same tokens** (rehearsed). **Measured:** [PERF-242](benchmarks/performance-index.md), 16 machines, an emulated 1 Gbit/s with a
switch: 64 and every 16 take a prompt of 1,024 tokens from 15.1 to 11.0 s; on an oversubscribed laptop the same settings send 31 to 42 percent of the datagrams again (10 with the usual window). On a laptop
a window of 64 without the larger buffer collapses. **Not measured:** loss or busy nodes on a real network.
## Qwen3.6 model, its ring, node files and node program (ADR 0103, 2026-11-28; experimental)
**Scope:** `mesh_engine::qwen36` and `qwen36::ring`, `mesh_model::qwen36`, and two example programs: `qwen36-ring-bundle` (mesh-model) and `qwen-ring-node` (mesh-peer, feature `real-model`). No CLI command of the product uses them, and no chat or tool format of this model is implemented: the programs take token ids. Run on the real weights and on a ring of 16 cloud machines (PERF-255 to PERF-258); never on a physical LAN.
**Node files:** `cargo run --release -p mesh-model --example qwen36-ring-bundle -- MODEL_DIR OUT_DIR [--nodes 16] [--split-embedding] [--split-attention | --whole-attention]` writes one file per node with its share (BF16), the final norm, its rows of the head and the embedding table (only its rows of it with `--split-embedding`). By arithmetic at the real widths on 16 nodes: about 5.3 GB a file, 4.4 GB with `--split-embedding`. Since 2026-11-30 the files also split the full attention's positions wherever the ring can (see below; about 200 MB more a node).
**One set of node files for every size of the ring (2026-12-05, [PERF-349](benchmarks/performance-index.md)).** **Scope:** `qwen-ring-node` and `mesh_model::qwen36`. **Default:** with `--bundle FILE` as before; **on** when `--bundle` names a FOLDER: the node takes its own file there (`node-NN-of-MM.bundle`) or, if it is not there, the files of the finer ring with the fewest nodes that has every one it needs (a ring of 8 from the files of 16: two files a node; of 4: four; of 2: eight). **Off:** name a file. **Needs:** files of one writing of one checkpoint (same options); every node of the ring reads them from its own disk. **Interactions:** a joined share splits the full attention where a ring of that size does and the files do (files written with `--whole-attention` give whole attention, so do not mix them with files written for the smaller ring with the split); `--split-embedding` files give a split embedding; the draft head goes along. **Resources:** the 16 files of the real model with the draft head are 91 GB of disk (measured); the node in memory is the same as from its own file; reading and joining the real model has NOT been timed. **Privacy:** no new data. **Tested:** byte identity on the tiny test checkpoint (files of 8 and 4 into 4, 2, 1); rings of 2, 4 and 8 processes on one PC wrote the same tokens either way (random weights). **Limitations:** saved conversations still belong to one size and place; nothing yet chooses the size or restarts a ring by itself; the library function that writes a joined file (`join_qwen36_bundles`) has no program of its own. **Seen in the same runs:** 3 of 36 ring starts ended at the first request (all from files written for the size); the cause was found later the same day and fixed (next paragraph). **A PC need not hold all 16 files:** with only files `2j` and `2j+1` of 16 in its folder it can take place `2j` or `2j+1` of a ring of 16 or place `j` of a ring of 8 (11.4 GB of the real model by arithmetic from the measured 91 GB; see [PERF-351](benchmarks/performance-index.md) for what of the 91 GB is repeated). Nothing yet copies the files between PCs.
**A node never waits for its own log (2026-12-05, [PERF-350](benchmarks/performance-index.md)).** **Scope:** every line `qwen-ring-node` writes to its standard output and error. **Default:** always; there is nothing to turn on or off. **What it does:** the thread of the ring hands the line to a thread that writes it (`mesh_peer::lines`); up to 4,096 lines wait, what comes on top is dropped and counted in a line; at its end the program waits up to 120 s for its last lines. The check of the 8-bit cache's kernel on an AVX-512 CPU now runs while the share is loaded. **Why:** a node held in a write serves no link, and after 10 s of its silence the others end the ring. **Resources:** one idle thread. **Privacy:** the same lines. **Tested:** two unit tests; a ring of 2 whose node 0 could not write its log for 25 s was lost 3 of 3 times with the program from before and answered 3 of 3 times with this one ([harness](benchmarks/qwen36-blocked-log-local.py)). **Limitations:** anything else that holds a node's thread for 10 s (the PC asleep, an antivirus holding the program, memory paged out) still ends the ring; a line may appear later than what it says happened; `nemotron-ring-node` still writes its lines itself.
**Node program:** `cargo run --release -p mesh-peer --features real-model --example qwen-ring-node -- --bundle FILE|FOLDER --nodes 16 --me I --hosts A,B,... --secret-file FILE (--scenarios FILE --out FILE | --prompt IDS --tokens N | --converse 127.0.0.1:PORT)`; every flag is listed at the head of [qwen-ring-node.rs](../apps/mesh-peer/examples/qwen-ring-node.rs).
**The supervisor: rings chosen, started and formed again by itself (2026-12-05, [PERF-352](benchmarks/performance-index.md), roadmap [R3.2](roadmap-qwen-product.md#r3-a-pc-drops-out-or-joins); experimental).** **Scope:** a second example program, `qwen-ring-supervisor` (mesh-peer, feature `real-model`; library `mesh_peer::supervisor`), which runs `qwen-ring-node` on its PC. **Default:** not used; a ring started by hand is as before. **On:** start one on every PC: `cargo run --release -p mesh-peer --features real-model --example qwen-ring-supervisor -- --files FOLDER --secret-file FILE [--converse 127.0.0.1:7000]` with `qwen-ring-node` beside it. `--files` is the PC's folder of node files of a ring of 16 (it may be empty); `--converse` is given on the PC people ask from. **Off:** end the program; its node ends with it. **What it does, with nothing set by hand:** the supervisors find each other (UDP broadcast, one message a second each); the one with the smallest identifier among those heard decides; the ring is the largest of 2, 4, 8 or 16 the PCs' files allow, node 0 on a PC people ask from; **each PC is given files to hold** (those of its place in the next smaller ring: of 16 PCs two files, of 8 four, of 4 or 2 eight) and copies from the others the ones it lacks (one file at a time, a PC giving two at once, 25 MB/s while a ring is set, no limit while none is); a PC not heard for 12 s is gone and a ring of the others is formed; the nodes of a ring end by themselves 10 s after a partner falls silent, and the ring made then leaves out a PC silent for more than 6 s; a larger ring takes over only when nobody has asked for 60 s; a PC whose node cannot read its share is tried once more, and the second time within 10 minutes it is left out for 10 minutes (the PC people ask from is never left out); a PC unheard for 7 days leaves the list; before that it is waited for, unless those there are for 60 s a smaller ring than their number could be (both of a pair gone, or a spare whose files could take a lost place): then the files are dealt among those there. Files are never deleted (a file found damaged is renamed, not deleted: [seals](#the-seals-of-the-node-files-2026-12-06-roadmap-r1)). **Where no ring at all can be formed** (one had formed, or PCs were given up) though the PCs there have between them every file, after 15 s only what makes a ring soonest is copied: the ring that needs the fewest files copied (of those, the largest), to its PCs alone; the others copy nothing meanwhile, and a copy of anything else is broken off; a PC whose copy gets nowhere for 90 s is passed over where another can take its place. (After both PCs of a pair of 16 that is 2 files to one PC, about 11 GB with the real model, by arithmetic.) **No ring is formed while no PC people ask from is heard** (nobody could ask it, and the memory is left free). **The address people ask at** stays while rings come and go: it takes the PC's key first (since 2026-12-06), then the node's conversation requests (below), **waits while a ring is coming** (being formed, or the PCs there have every file between them and more of one keeps arriving; an hour at most in all), tells the program there is none 120 s after nothing is coming, saying why (which files no PC there has and which PCs have them, or what is under way), and when a ring ends with a request unanswered writes `{"error": ...}` and ends that connection (the next ring has read nothing of the conversation); `{"supervisor": "status"}` on it is answered with the ring (`state`, `why`, whether one is `coming`, the `missing_files` no PC there has), each PC with its files, place, state and the copy under way there (`copying`: file, bytes, of). **Flags:** `--local-key-file FILE` and `--no-local-key` ([the PC's key](#the-pcs-key-on-the-ports-where-programs-ask-2026-12-06): **on by default since 2026-12-06**), `--peer HOST[:PORT]` where the network does not carry broadcasts (one PC naming another is enough: addresses are passed on), `--port` (47500: UDP between supervisors and TCP for files), `--base-port` (47000: the nodes' UDP links, 256 numbers from it, each ring taking the other half than the one before), `--bind`, `--no-broadcast`, `--name`, `--node PROGRAM`, `--no-copy`, `--copy-limit MB` (**off** unless given: the most a copy to that PC takes of the network, in millions of bytes a second; without it all there is while there is no ring, 25 while one runs), `--timing key=seconds,...` (trials only), and after `--` flags for the node. A flag the node refuses shows as "could not read its share". **Said by itself:** a supervisor writes a line when its own thread did not run for 2 s or more, when a PC it hears again had been silent for half of what makes a PC gone or longer, and when a message to a PC it hears cannot be sent. A message between supervisors is packed to stay inside one network frame (about 800 bytes with 16 PCs, unit test). **Needs:** the same build on every PC (the messages of an earlier one are not understood) and the same secret; without one only supervisors of one PC (loopback, no broadcast); clocks within 120 s of each other when a PC is first heard; it keeps in `FOLDER/supervisor` its identifier, the list of PCs, what it found sound of the files (`verified.json`) the last 8 node logs and, in `saves`, the conversations its node saves when the interface asks (sealed, below), and beside each node file its seal. **Resources:** while a ring is set the PC's memory is that of its node; **disk** as above, about 11 GB a PC of 16 with the real model (arithmetic), up to 46 GB with 4 PCs or fewer, plus what it held before; **network:** a message a second to each PC, and the copies. **Privacy:** messages between supervisors are authenticated with keys derived from the ring's secret, **not encrypted**: the PCs' names and addresses, which files each holds, how far its copies are and the state of the ring are readable on the network. Files are copied authenticated and **not encrypted** (the public model's weights), and each node file has a seal (SHA-256 and length) that a copy is checked against ([below](#the-seals-of-the-node-files-2026-12-06-roadmap-r1)). Whoever holds the secret is trusted to say what ring is formed and to send files. The status request and the node's log (token counts and speeds, in `FOLDER/supervisor`) name the PCs; no conversation text is in them. **Tested:** unit tests of the choice of the ring and of the files, the messages, the copies and the address; **on one PC** supervisors as 8 and 16 PCs with a random stand-in, one holding the files: copies made, a PC lost, back, both of a pair lost, the PC people ask from lost, each ring writing the tokens a ring of its size started by hand writes, once also with a secret file (still loopback); there a PC lost while the ring wrote was said to the program after 10 s and its next request answered 24 to 27 s after the loss ([PERF-352](benchmarks/performance-index.md), [harness](benchmarks/qwen36-supervisor-local.py), [raw](benchmarks/qwen36-supervisor-local.txt)); and with the copying of what makes a ring first (2026-12-06), a request asked at once after both PCs of a pair were lost was answered after 49 and 39 s (8 and 16 stand-ins; the build before: 62 and 63 s, most of that difference being the trial's shorter wait), and with copies held to 3 MB/s after 218 s, without being told there was no ring ([PERF-353](benchmarks/performance-index.md), [raw](benchmarks/qwen36-supervisor-wait.txt)). **NOT tested:** two real PCs, a network, the real model, Linux or WSL2 (whose usual network is not likely to carry broadcasts: use `--peer`; not tried), a firewall. **Limitations:** **a ring of any size needs all 16 files among the PCs there:** if the PCs that hold some file are all gone (both of a pair, when each file is on two PCs only), no ring forms until one returns; one PC that keeps all 16 files (about 91 GB with the real model) prevents it, and the supervisor never takes files away from it; nothing installs it as a service or opens the firewall (roadmap R8); a ring that replaces one has read nothing: the conversation is sent again by the program, and **saved states are not taken over** between sizes or to another PC (a save belongs to a place of a ring of one size; the supervisor gives its node the same `saves` folder in every ring, so a later ring of the same size with the same PCs in the same places finds them; a PC that takes a lost one's place has none, and nothing copies saves between PCs: a copy would help only where a spare stands in for a lost PC, and a conversion between sizes is engine work, both **not built**; the interface reads the conversation again); a copy broken off starts again from the beginning; the free disk is not looked at before a copy; node files have seals only since 2026-12-06, and what they do and do not keep out is [below](#the-seals-of-the-node-files-2026-12-06-roadmap-r1); if the network splits, each part forms what it can; sizes other than 2, 4, 8 or 16 leave PCs idle; nodes that cannot reach one another (a firewall) are given up only after 600 s.
**`--end-with-stdin`** (`qwen-ring-node`, 2026-12-05): **off** unless given; the node ends (exit 3) when its standard input ends. The supervisor gives it, so that its node does not outlive it. Do not give it to a node whose input is not a pipe held open (it would end at once).
**NOTHING NEEDS TURNING ON** (the owner, 2026-11-30: the application decides; [PERF-277](benchmarks/performance-index.md)): the program takes the 8-bit cache of the full attention and, from node files or the checkpoint, the split attention, and the ring itself chooses its wire when it starts (all three below). **ON BY DEFAULT in this program (unlike in the library):** an integer wire (`--wire auto`, chosen by the ring; the 8-bit one alone +0.0011 +-0.0021 nats, PERF-255) and the integer kernel with its further parts (all together with the 8-bit wire +0.018 +-0.005 nats, PERF-256: inside the quality rule on the real weights, on 8 texts of 384 tokens of code and prose; longer contexts and coding tasks NOT measured): the integer kernel (`--int base|none|MASK`: experts' gate and up at 4 bits, mixers at 6), head, router and the experts' down rows at 7 bits (`--more head,router,down|all|none`). `--exact` turns all of them off (BF16 weights, float32 wire and float32 cache; a split attention still splits from its length, which changes the order of its additions). **On by default, no effect on the tokens:** reading the next weights ahead during the exchanges (`--no-read-ahead`), busy polling on Linux (`--busy-poll MICROS`, 0 off), the thread pinned to a fast core (`--no-placement`). **Off unless asked:** `--split-embedding` (about 950 MB less a node by arithmetic, one more exchange a pass; the same bits), `--pieces`, an emulated network card (`--link-mbps`, `--link-mtu`, `--link-switch`). **On by default since 2026-11-29: the exchange in groups of four** (`--radix 4`, the owner's choice; PERF-258): a ring of 16 takes 2 steps instead of 4, each sending to three partners (50 percent more bytes). **Turn off** with `--radix 2` (scenarios `"radix": 2`): the plain butterfly. Scope: `qwen-ring-node` only; the library (`UdpExchange::set_radix`, `forward_in_threads`) keeps the butterfly unless asked. Applies on a ring of 4 or more to messages of up to 16 KB on the wire (a decoding token's); longer ones go by the butterfly. Same on every node. A message in `--pieces` above 1 does not go by groups: without `--radix` such a run or scenario takes the butterfly; `--radix 4` with it is refused. **Network:** a ring of 4 to 16 needs one or two more UDP ports a node (`base + log2(nodes) + k`; the kit's security group opens 17891 to 17896): where only the butterfly's ports are open, open these or run with `--radix 2`. Same bits as the butterfly on the 4-byte wire (so `--exact` stays exact); on the 8-bit and 2-byte wires other bits (each sum rounded once a group step instead of twice), the same on every node. A long message (butterfly) and a short one (groups) are therefore rounded differently, so a text read in other cuts (a conversation's turns against one reading) may be rounded differently: whether that changes the written text is NOT measured. Rehearsed with 4 and 16 processes on one PC, one late; as the default ([qwen36-ring-rehearsal.py](benchmarks/qwen36-ring-rehearsal.py), stand-in checkpoint): 16 processes on Windows and on Linux, one 20 s late, and a conversation on 4 nodes on Windows. **On by default since 2026-11-29: a long prompt is read in parts and long sums go halved** ([PERF-262](benchmarks/performance-index.md)); both give the bits of whole passes summed by the butterfly, so quality is unchanged. (1) `--read-parts N` (scenarios `"read_parts"`, 1 to 8; default 4 since [PERF-331](benchmarks/performance-index.md), 2 before: on the ring of 16 a 4,000-token read about 5 percent faster in four parts, the same tokens; **off:** `--read-parts 1`): a pass of at least N x 32 rows is cut into N parts; one part's exchange runs in a thread of its own while the next computes. Cost: that thread polls while it waits, so **one more core is busy while a prompt is read** (on a PC with no core to spare it slows the computing); nothing is read ahead during such a pass; its `exchange` time is only the waiting. (2) halved long sums (scenarios `"halving"`; **off:** `--no-halving`): messages above 16 KB on a ring of 8 or more; at 16 nodes 2.75 vectors a node in 7 steps instead of 4 in 4, the same links and ports. Neither touches writing (a token's messages are 2 KB). Both apply in a conversation too. Scope: `qwen-ring-node`; the library (`Qwen36Node::set_read_parts`, `UdpExchange::set_halving`) keeps them off unless asked. Same on every node. Tested: bit identity in the engine's and model's tests, 16 processes on Windows and Linux with one node late, a 4-node conversation. **Measured locally only** (one laptop, slowed emulated card: 1.27 to 1.5 times faster reading); the ring of 16 and the fast network are NOT measured. **Off unless asked: guessing the next token** (`--guess`, scenarios `"guess": true`; [PERF-263](benchmarks/performance-index.md)): while writing, the following token is guessed from what was read and read together with the one before it; the same tokens and state, a wrong guess undone; a conversation too; the same on every node; scope `qwen-ring-node` (library: `Qwen36Node::next_after_guess`, `Conversation::set_guessing`). Computes more (wrong guesses are thrown away) and keeps one more core busy. **Measured locally: no gain** at the 51 percent of right guesses of recorded text (0.95 times; a right guess alone 1.24 times faster); not measured on the ring. `"guess_from"` in a scenario gives the guesses from outside, for measurements only. Off unless asked: `--overlap` (scenarios `"overlap": true`) has the sums of a round's rows (a guess's, a draft head's) in flight together ([PERF-266](benchmarks/performance-index.md): the same bits, only messages up to 16 KB; until 2026-12-03 only while no layer split its attention, since [PERF-332](benchmarks/performance-index.md) past `split_from` positions too, the split attention's tables travelling beside the partial sums (the group's size a power of two), 9 to 12 percent faster writing there with four processes of one laptop, the tiny test checkpoint and 200 microseconds of added latency; on the ring of 16 rounds of three drafts at 16,000 positions fell from 90 to 75-78 ms ([PERF-335](benchmarks/performance-index.md)); **slower on the real ring in the first measurement**, 45.7 against 53.4 tokens a second with every guess right, on the 8-bit wire; its thread waited differently from a blocking sum, which [PERF-291](benchmarks/performance-index.md) changed, costing about 5 percent of a sum). **Run again on the real ring ([PERF-291](benchmarks/performance-index.md)): at an emulated 1 Gbit/s with the 4-bit wire the rows of a draft round with their sums in flight write 7 to 27 percent faster than one after the other (2 drafts 57 to 61 tokens a second against 48 to 50; without drafts 44); on the fast network it is slower (58.5 against 62.7 with 1 draft).** **Since [PERF-293](benchmarks/performance-index.md) the ring chooses it at its start** (with the layout of a round, PERF-290), in `qwen-ring-node`; `--overlap` / `--no-overlap` and the scenarios' `"overlap"` force it always or never; the library's `UdpExchange::set_overlapping` now defaults to allowing it and `Qwen36Node::time_rounds` / `set_round_flight` decide. **Run on the real ring ([PERF-293](benchmarks/performance-index.md)): it chose the sums in flight at 1 Gbit/s (+12 to +15 percent) and not on the fast network.** For measurements only: `--link-delay-us N` (scenarios `"link": {"delay_us": N}`) adds a latency to the emulated card. **Quality check only, not a wire:** `qwen36-quality-check` also emulates 4- and 5-bit block formats of the exchanged sums (`fp4-bN`, `fp5-bN`, `int4-bN`; measured on the real weights, [PERF-264](benchmarks/performance-index.md): `int4-b16` and `fp5-b32` inside the quality rule, the 4-bit floating ones outside). **Off unless asked: saving what was read** (`--state-dir DIR` on every node, conversation only; requests `{"save": "name"}` and `{"load": "name"}`; [PERF-265](benchmarks/performance-index.md)): every node writes its share to `DIR/NAME.node-NN-of-MM.talk` on its own disk and reads it back, in this run or a later one, so a text that is the same as before (an agent's instructions) is not read again; the same tokens as without. Loaded only if every node can and all the files are of one saving; a save that a node cannot write leaves the earlier one of that name; during a save or a load the nodes wait for a slower disk up to 600 s, so a node that dies then is noticed that late ([PERF-274](benchmarks/performance-index.md)); files saved before 2026-11-30 are refused. Refused for another model, node, ring size, integer parts, exchange (`--radix`) or cache kind; **not for another wire** since 2026-11-30 (the wire only rounds the sums of what is read next, and the ring may choose another one when it starts again). Saved points (`mark`) are not saved and are forgotten by a load. **Privacy: the files hold the conversation, readable as its text** (the tokens are in them), **since 2026-12-06 sealed** (below); nothing is written without `--state-dir` and a `save`. Disk: with the defaults (split node files, 8-bit cache) 262,144 tokens are 213 MB a node; with `--cache f32` and whole files about 20 KB a token a node (derived). Time, measured on one laptop's disks for one node's caches only ([PERF-273](benchmarks/performance-index.md)): that file saves in about 1 to 3 s and loads in about 0.4 to 1.4 s; with `--cache f32`, split, 839 MB, 5 to 8 s (up to 35) and 2 to 6 s; the ring and its disks are NOT measured. Names: 1 to 64 letters, digits, `-`, `_`, checked by every node before it names a file (since 2026-12-05). On Linux the folder and the files are made readable by their owner alone (mode 700 and 600; a folder already there keeps its own); on Windows they take the rights of the folder they are in. **Sealed on disk since 2026-12-06** (AES-256-GCM with a key from the ring's secret: [below](#saved-conversations-sealed-on-disk-2026-12-06-roadmap-r1)); files written before that are refused. **Recorded, no option (Linux):** each scenario's result holds what the node's system counted of datagrams dropped or held back (`system_counted`; reading `/proc/net`, `/sys/class/net` and running `ethtool -S` twice a scenario, outside everything timed; counters and interface names only, no addresses; absent where the system has none, so none on Windows), and the links' datagrams that arrived ahead of a missing one ([PERF-259](benchmarks/performance-index.md)); a conversation records none. Seen in that rehearsal: the Windows and the Linux builds wrote different tokens for the same scenario, also by the butterfly on the 4-byte wire (so it is older than this default): the bits depend on the build; a ring mixing the two has NOT been tried. **Measured on the real ring of 16** ([PERF-258](benchmarks/performance-index.md)): 53.0 tokens a second against 40.9 without it (three prompts, six readings each way), 34.7 against 29.7 after 4,000 tokens, 36.4 against 32.6 at an emulated 1 Gbit/s with a switch (50 percent more bytes cost less than the steps saved there). **Observed:** a prompt pass can stall for tens of seconds on every node, losing datagrams (19 s and 29 s in two launches; [PERF-259](benchmarks/performance-index.md), cause not found; not shown to be due to this option). **Quality:** inside the rule on the real weights, +0.014 +-0.005 nats against the exact ring where the default is +0.018 ([PERF-261](benchmarks/performance-index.md), 8 texts of 384 tokens). That check sends every sum of the variant by groups, while the program sends a long message by the butterfly: each way alone is inside the rule, the program's mix itself has not been measured. `--threads` defaults to 2 (the same bits at any number).
**The full attention over a long context** ([PERF-260](benchmarks/performance-index.md)). **On by default, no effect on the tokens:** a node with one query head (a ring of 16) shares that head's work among its threads once the context passes 512 positions; `--attention-threads N` (scenarios `"attention_threads"`) sets how many: 0, the default, the node's `--threads`; 1, none. Scope: `qwen-ring-node` and `Qwen36Node::set_attention_threads` (library, default the node's threads). **Off unless asked: `--cache bf16`** (scenarios `"cache": "bf16"`; the program's default is `--cache int8`, below; library: `Qwen36Node::set_cache_kind(CacheKind::Bf16)`, only on an empty sequence): the attention's keys and values kept in BF16, about 10 KB a position a node instead of float32's 20 and half its bytes read at every token. **It changes the output** (the same on every node, whatever the passes or threads); its quality: inside the rule on 8 texts of 384 tokens, +0.016 +-0.005 nats against the exact ring where the default is +0.018 ([PERF-261](benchmarks/performance-index.md)); over a text of 4,096 tokens +0.000 +-0.003, inside the rule ([PERF-264](benchmarks/performance-index.md)); beyond that NOT measured. Same value on every node. Not applied to the model in one process. **Measured on the ring of 16** (PERF-260), after 4,000 tokens: 35.2 tokens a second with one attention thread, 41.1 with the default two, 42.9 with four; with the BF16 cache 39.5, 42.9 and 44.5. **Diagnostic, always on:** a wait of 100 ms or more for a partner's message is printed and kept in the result (`prompt_slow_waits`, `decode_slow_waits`; `UdpExchange::take_slow_waits`; PERF-259). **Quality check variants:** `--variant NAME=INT/MORE/WIRE[/r4][/cache-bf16|/cache-int8][/split-N][/skip-S][/draft-K]` (`/draft-K`, 1 to 8, benchmark only: how often the checkpoint's draft head is right while that ring writes, PERF-281; needs a checkpoint with `mtp.*`).
**On by default since 2026-11-30: the 8-bit cache** (`--cache int8`, scenarios `"cache": "int8"`; [PERF-270](benchmarks/performance-index.md), [PERF-277](benchmarks/performance-index.md); scope `qwen-ring-node`; the library keeps float32 unless `set_cache_kind(CacheKind::Int8)` is called): the attention's keys and values in 8-bit integers, one scale for each head's key or value (256 values): about 5 KB a position a node instead of 20. The scores are exact integer dot products (VNNI where the CPU has it, AVX2 or plain loops otherwise: the same bits on every CPU), and since [PERF-272](benchmarks/performance-index.md) the values are summed in integers too, with the weights in 16 bits, a scale for each head every 128 positions (the same bits on every CPU; outputs within about 0.002 percent of the earlier float32 sum on random data; the quality figures below were measured with the float32 sum and have since been repeated with it: inside the rule, [PERF-282](benchmarks/performance-index.md)). **Deactivate:** `--cache f32` (or `--exact`). Only on an empty sequence, the same on every node; saved conversations of another kind are refused. Works with the split attention, reading in parts, guessing and saving (bits tested on the tiny checkpoint). **It changes the output**; quality on the real weights inside the rule: with the split, +0.008 +-0.003 nats a token against the exact ring over 7,159 positions, +0.000 on a text of 4,096 tokens ([PERF-270](benchmarks/performance-index.md)); longer contexts and coding tasks NOT measured. Measured locally (one laptop, the split attention of one node, random numbers): what it costs a token and what PERF-272 changed are in [PERF-270](benchmarks/performance-index.md) and [PERF-272](benchmarks/performance-index.md). At short contexts too it is not slower (the whole attention, ten layers, same laptop, PERF-277: 0.87 times float32's time at 256 positions writing, 0.5 at 4,096, 0.3 at 8,000; 1.06 times at 256 positions reading, within the readings' spread). Below the split's length the program therefore runs the 8-bit cache without the split: the same arithmetic as the measured variant with another order of additions, **measured for quality in [PERF-282](benchmarks/performance-index.md) (+0.016 nats a token, inside the rule)**. The ring is NOT measured.
**Off unless asked: leaving small weights out** (`--leave-out SHARE`, scenarios `"leave_out"`; library `Qwen36Node::set_attention_skip`; [PERF-270](benchmarks/performance-index.md); experimental): only with a split attention (the default node files; refused otherwise) and from the split's length on. Each head may leave out, of its weights over a node's own positions, the smallest ones that together are at most SHARE of its weight there (from 0 to under 1; 0, the default, none); the values of groups of 4 positions that no head of the node keeps are not read. Only on an empty sequence, the same on every node; a conversation saved with one share is refused by another. Each scenario's result gives `left_out`: the share of weights kept and of the groups read. **It changes the output**; quality inside the rule at 0.001 and 0.01 on the real weights (with the 4-bit wire and the 8-bit cache, +0.021 and +0.024 nats a token; [PERF-270](benchmarks/performance-index.md)), **but it saved almost nothing there: 99.6 and 96 percent of the values were still read** (contexts up to 4,096 tokens; longer ones NOT measured). Cost when it saves nothing (local, random data): about 25 percent more attention time ([PERF-270](benchmarks/performance-index.md)).
**On by default since 2026-11-30: the ring chooses its wire** (`--wire auto`, scenarios `"wire": "auto"`; [PERF-277](benchmarks/performance-index.md), the 4-bit format [PERF-264](benchmarks/performance-index.md); scope `qwen-ring-node` and `mesh_engine::wire_choice`; the library's own default stays the 8-bit wire). Once the ring is complete, every node times a token's sums (two a layer, one row each: 80 on the real model) on the 8-bit wire and on 4-bit integers with an FP16 scale every 16 values (`int4`: 5 bits a value against 8.25), with the run's network settings: one round that does not count, then five rounds of 40 sums on each wire, alternated, the median round of each. `int4` is taken only if it shortens a token's sums by **1 ms and 15 percent or more**, else the 8-bit wire; every node takes node 0's two times, so all choose alike; node 0 prints them and each result file records them (`wire_choice`). **Deactivate:** `--wire q8` or `--wire int4` (then nothing is timed); `f16` and `f32` as before. A scenario with no `wire` takes the run's choice, made once with the run's network, not the scenario's own. **Cost:** 400 small sums at the start (under a second on this laptop). No effect on privacy or disk. **It changes the output** between the two wires (as every rounding wire does), so the same prompt may be written differently on two networks, or on a ring whose network is near the threshold from one start to the next. Quality on the real weights, both inside the rule: the 8-bit wire +0.005, `int4` +0.020 +-0.004 nats a token against the exact ring (7,159 positions, one text of 4,096 tokens; sums all by groups of four there); with the split and the 8-bit cache and 0.001 left out, +0.021. **Measured locally only** (4 processes, a stand-in with 8 sums a token): PERF-277 gives what was chosen with and without an emulated card on Windows and on Linux; the ring of 16 and a network between two PCs are NOT measured.
**On by default since 2026-11-30 wherever the ring can: the attention's positions split among the nodes of a key/value head** ([PERF-268](benchmarks/performance-index.md); experimental). **Where:** two nodes or more for every key/value head (the real model: rings of 4, 8 and 16; 16 nodes: 8 each). `qwen36-ring-bundle` writes such files unless given `--whole-attention` (`--split-attention` asks for them and fails where the ring cannot), `qwen-ring-node --model` builds its share so, and `--bundle` does what its file says (library: `splits_attention`, `Qwen36NodeBuilder::split_attention`, `load_qwen36_nodes_with`, `write_qwen36_bundles_with`; the library's other loaders keep the attention whole). Files written before 2026-11-30 without `--split-attention` stay whole until written again. **The length it applies from:** `--split-from N` (scenarios `"split_from"`; library `set_attention_split_from`; default 8,192; 0: from the start), refused on files that do not split; the same on every node, changed only on an empty sequence. **Deactivate:** files made with `--whole-attention`, or `--split-from` longer than the contexts; the same kind of files on every node. The length of 8,192 was chosen with the float32 cache; with the 8-bit cache the best length is NOT measured. **Below that length nothing changes** (the same bits). **From it on:** each node keeps an eighth of the further positions, reads an eighth at every token, computes all 8 heads of its group over it, and the nodes exchange one more short message per full layer. **Cost:** about 200 MB more weights a node (the queries and output columns of the group's heads, derived) and the first 8,192 positions' cache kept twice over for the node's own eighth. **The output from the length on is not the same bits as without** (float order and rounding; since PERF-270 the values are added in blocks of 1,024 positions, the same bits on any number of threads); its quality on the real weights is inside the rule (+0.008 +-0.003 nats a token, split from the start, 7,159 positions, [PERF-270](benchmarks/performance-index.md); longer contexts NOT measured). Saved conversations of one setting are refused by another. `--cache bf16`, `--attention-threads`, reading in parts and guessing work with it (bits tested on the tiny checkpoint; a rehearsal of 8 processes over UDP). **When several new rows are read in one pass** they now go through the positions together, 16 at a time, a block of 1,024 positions after the other (the same bits as one row at a time; no option; [PERF-272](benchmarks/performance-index.md)); leaving weights out still takes one row after the other. **Measured locally, no exchange** (the ten full layers on one laptop): about 5 times faster at 131,072 and 262,144 positions; the ring is NOT measured. Quality check: `--variant NAME=INT/MORE/WIRE/split-N`.
**Every node must be started alike** (2026-11-30, PERF-277; no option): once the ring is complete the nodes compare, with node 0's, what changes the messages or the bits (split or whole attention, whole or split embedding table, integer parts, cache, split length, leave-out, the wire as asked, exchange, reading in parts, guessing, the scenarios); if any differs, every node stops with a message saying which side it is on. It does not compare the node files' weights.
**Per scenario:** `int` (`none`, `base`, a mask; `@B` mixers' bits), `more`, `threads`, `wire` and the network settings; the integer kernel stays on a share once there (BF16 scenarios first). **Quality check (example program; on the real weights 2026-11-28: the 8-bit wire, PERF-255, and five integer variants, all inside the rule, PERF-256; a ring in one process on integers needs `vm.max_map_count` raised on Linux):** `qwen36-quality-check CHECKPOINT --texts T.safetensors [--variant NAME=INT/MORE/WIRE]` compares a 16-share ring with each shortcut against the exact one on the same texts (about 70 GB of memory at the real widths). **Cloud kit:** node files, quality check and the ring of 16 run (34 to 38 tokens a second with the defaults, PERF-257) ([kit](benchmarks/cloud-kit-qwen36/README.md)). **Threads and heads:** a node with several heads (one process holding the model, rings smaller than 16) computes them side by side on its threads, the same bits (PERF-254); a node of 16 has one head of each. **Benchmark only:** `cargo run --release -p mesh-model --example heads-bench -- MODEL_DIR [--threads 1,2,4,8] [--tokens 48] [--contexts 32,1024]` times one process at several thread counts. **Library:** `with_integer_stack`, `with_more_integers`, `split_embedding`, `set_read_ahead`, `set_threads` on a node; all off or as built unless called, except reading ahead (on, where the link allows it).
**Several conversations held on the ring, written in turns (2026-12-02; [PERF-311](benchmarks/performance-index.md); `qwen-ring-node --converse`, library `Qwen36Conversations`, `Qwen36Node::swap_sequence`):** on by itself: the ring starts at conversation 0; a request `{"conversation": k}` (below 1,048,576) puts the ring to work on conversation `k`, a new and empty one if there is none, and `{"close": k}` forgets one held aside; each keeps what it read (its states, caches, the draft head's, saved points), so changing reads nothing again and copies nothing. **How many:** at most `--conversations N` (1 to 256, default 8, the same on every node) are held at once; a new one beyond is refused until one is closed. Every other request (append, read, mark, back, reset, save, load) applies to the conversation at work. **Together ([PERF-312](benchmarks/performance-index.md); library `Qwen36Conversations::write_together`, `Qwen36Node::next_tokens_together`):** a request `{"together": [{"conversation": k, "append": [ids]}, ...], "max_new": N, "stop": [ids]}` (1 to 64 conversations; a new one needs an "append"; one without writes on from its last turn) has each read its append and write one token in turn, then all that go on **write together**: one row each in one pass, each layer on its conversation's state, the sums travelling a row at a time while the others' rows are computed (in flight together where the ring found that faster). **No draft head while several write**; the last one left writes on alone, with it. **Rows grouped in a part** (`--together-parts N` on every node, library `Qwen36Node::set_together_parts`; OFF unless set, for measurements; [PERF-313](benchmarks/performance-index.md)): the rows are read in at most N parts instead of one a row, a part's linear layers and experts computing its rows together (each on its own state), the full attention row after row on each cache; never so few parts that a rounding wire would sum a part otherwise than a row (the same tokens). Locally it computes 16 to 33 percent less a row with 4 to 16 conversations, **but on the ring of 16 it is slower** ([PERF-314](benchmarks/performance-index.md): 8 users 65.6 tokens a second together in one part and 81.1 in two, against 105.1 with a row a part; 2 and 4 users likewise): keep it off. Nodes now agree at start on `--conversations` and `--together-parts`. Each conversation writes the tokens it writes alone. Answers: one `{"conversation": k, "token": id}` a line, then `{"done": true, "conversations": [...]}`. **Turns otherwise:** every other request works on the conversation at work. **Measured locally** (two processes, a stand-in of 8 layers, an emulated 1 Gbit/s card): 2 and 4 conversations together wrote 1.34 and 1.45 times as many tokens a second as one after another with a 300 us delay, 1.58 and 1.76 times with 1,000 us. **Measured on the ring of 16** ([PERF-314](benchmarks/performance-index.md), emulated 1 Gbit/s, short contexts): 2, 4 and 8 users wrote 29.8, 20.4 and 13.1 tokens a second each (59.6, 81.6, 105.1 together); one alone with drafts 67 to 70 on chat. **Memory:** each held conversation keeps its own on every node: the linear layers' states (about 4 MB at the real widths) and its attention caches (about 213 MB at 262,144 tokens with split files and the 8-bit cache, tens of MB at a few thousand; not measured with several). **Privacy:** conversations are NOT protected from each other: whoever can send requests can switch to any of them and write on from it. **Same tokens:** a conversation writes what it writes alone on the same ring started the same way (the ring's own choice of wire at start, which changes bits, can differ between starts: `--wire` fixes it). **Tested:** `conversations_held_in_turns_write_what_each_writes_alone` (rings of 1 and 4, draft head, split attention past its length, 4-bit wire; what each would save at the end is, byte for byte, what it saves alone) and the node's protocol with two processes ([script](benchmarks/qwen36-conversations-local.py)). **Not measured on the ring of 16:** the turns and the changing themselves (writing together: above).
**The ring's secret and its links** (since 2026-12-05, [roadmap R1](roadmap-qwen-product.md#r1-security); scope `qwen-ring-node` and `nemotron-ring-node`, library `mesh_peer::udp_link` and `ring_access`): **always on**, no way to turn the encryption off. **Secret:** 64 hexadecimal digits, the same on every node, by `--secret-file FILE` (keep the file readable by its owner only; the program does not check that) or `--secret HEX` (visible to other programs of the PC in the list of processes; the node says so); both together are refused. **Default: none**, and then a node starts only if every address of `--hosts` and the one it listens on are this PC's (loopback or `localhost`); `--bind`, not given, then is the node's own address, else all addresses. Until 2026-12-05 a node without `--secret` used a constant in the source on all addresses. **Keys:** at the start each link greets its partner (datagrams authenticated with the secret, repeated every 100 ms until answered, waited for up to `--startup-secs`) and both draw a fresh random value, so every link of every run has keys of its own; no cost a datagram beyond a four-byte comparison (the ring's speed with this change is NOT measured). **Compatibility:** builds before 2026-12-05 do not join a ring with these, and a node started again during a run is not taken back (the run's links do not answer a new greeting). Different secrets or ring sizes: each node says it heard a greeting it could not verify and ends after `--startup-secs` (900 s unless told). **Limits:** no ephemeral key exchange, so traffic recorded earlier can be read by someone who learns the secret later; whoever holds the secret is trusted; anyone on the network can still flood or delay the ports; the secret is distributed by hand. Tested: unit tests of the greeting (loss, replay, another run, secret or link, a real socket pair), two real node processes with no secret, with a file and with different files, the node-loss and agent checks on one PC ([PERF-347](benchmarks/performance-index.md)); **not between two PCs**. **The conversation port** of a node started alone asks for no key unless given one ([the PC's key](#the-pcs-key-on-the-ports-where-programs-ask-2026-12-06), below): any program or user of node 0's PC can use it, so the program refuses an address that is not loopback. A request is a line holding a JSON object of at most 32 MiB; **any other line ends the connection** (empty lines pass), so the body of a web page's request is no longer run (it was until 2026-12-05, PERF-347); a page cannot be told apart from a program that speaks the protocol some other way, which is what a key is for. **Still true:** a node lost ends the whole ring, in about 10 s, with no error line to the program asking (PERF-347); node files carry no checksum. **Resources:** A node holds about 5.4 GB at the real widths in BF16 (random weights) and the full attention's cache grows with the context: with the 8-bit cache about 5 KB a token of context below the split's length and an eighth of that beyond (213 MB at 262,144 tokens with split files); `--cache f32` four times as much, `bf16` twice. The integer kernel needs widths that are multiples of 32 in every share (the real widths are).
**Tested:** the tiny model against the reference's code; rings of 1, 2, 4 and 8 nodes; node files against the ring built from the checkpoint (same bits, a cut or longer file refused); four processes writing the reference's tokens with `--exact` on Windows and Linux; sixteen processes with a stand-in of the real widths, one started late ([PERF-251](benchmarks/performance-index.md)). **Measured:** a node's compute ([PERF-249](benchmarks/performance-index.md)) and the ring of 16 ([PERF-257, PERF-258](benchmarks/performance-index.md)).
**Two real layers of Qwen3.6 against `transformers` (2026-12-06; roadmap [R6](roadmap-qwen-product.md#r6-correctness-against-the-original-code); check only, not a product feature):** **Scope:** a developer check. **Default:** off. **Activation:** run `docs/benchmarks/qwen36-real-layers-reference.py OUT_DIR TOKENIZER_JSON CONFIG_JSON` (reads byte ranges of the public checkpoint; refuses beyond `--cap-bytes`, default 2,000,000,000), then `MESH_QWEN36_REAL_LAYERS=OUT_DIR/folder cargo test --release -p mesh-model --test qwen36_real_layers -- --nocapture`. **Deactivation:** do not run it; without the variable the three tests return at once. **Needs:** network access to the model's repository, 4 GB of disk, torch (CPU) and `transformers` with `qwen3_5_moe`, memory for the reference's float32 experts of two layers (6.4 GB) and more (peak not measured; the laptop had 31.7 GB). **Resources and privacy:** about 1.2 GB read (the pinned revision, anonymous range requests, nothing sent but the range; the log keeps file names and byte counts), 3.4 GB written outside the repository; none of it is committed. **Tested:** 2026-12-06, one Windows laptop: the same experts and gaps of 1e-6 to 4e-5 on layers 0 and 3 ([ADR 0103](adr/0103-qwen3-6-35b-a3b-on-the-ring.md), [raw results](benchmarks/qwen36-real-layers-check.txt)). **Limits:** two of 40 layers, 16 positions, the float32 exact path only; it is not the comparison of all layers (that is the next entry).
**All 40 layers of Qwen3.6 against `transformers` (2026-12-06/07; roadmap [R6](roadmap-qwen-product.md#r6-correctness-against-the-original-code); check only, not a product feature; it is run through the cloud kit, not through any command of the product):** **Scope:** a developer check of the whole Rust model against transformers' own classes chained one layer at a time in float32. **Default:** off; nothing in the product, the ring or the supervisor starts it. **Activation:** on a machine with 256 GiB: `python -I docs/benchmarks/qwen36-streamed-reference.py CHECKPOINT_DIR OUT_DIR [--ids ...] [--prefill 12] [--threads N] [--also-whole]`, then `qwen36-real-check CHECKPOINT_DIR --reference OUT_DIR/reference.safetensors --threads N --out FILE` (`cargo run --release -p mesh-model --example qwen36-real-check -- ...`; exit status 0 only when all four checks pass). In the cloud: the kit of [cloud-kit-qwen36](benchmarks/cloud-kit-qwen36/README.md) (`launch_real_check.ps1`), which **spends money** (about USD 1 plus VAT in the run that worked) and refuses to start without the owner's words, a fresh readiness check and a clean repository. `--also-whole` is for small checkpoints only (it runs the whole model in one piece too). **Deactivation:** do not run it. **Needs:** the pinned checkpoint (71.9 GB), Python 3.13 with torch (CPU) 2.15 and `transformers` 5.24 with `qwen3_5_moe` (the real run's versions), memory for the Rust model's BF16 weights (about 67 GB, and up to twice that while it is built: derived from the code; the failed first launch, on 128 GiB, probably ended on it, unproven) and for one layer in float32; Linux x86_64 for the static program of the kit. **Resources and privacy:** the checkpoint is brought to the node by the stack's download function from the model's repository and files host (a host allowlist, each file checked against a pinned SHA-256); nothing of the project is sent; the node has no internet gateway and the stack is deleted at the end. **Tested:** 2026-12-06/07, one 32 vCPU / 256 GiB (AMD EPYC 9R14): four checks passed, the experts of all 16 rows of all 40 layers the reference's, worst layer gap 2.2e-6, one 16-token prompt ([PERF-360](benchmarks/performance-index.md), [raw results](benchmarks/qwen36-real-all-layers/qwen36-real-all-layers-results.json)). **Limits:** one short prompt; no long positions; not the draft head, the vision tower or the integer and 4-bit variants; the float32 reference is chained by hand and agreed with transformers' whole-model run on a random stand-in only; no altered-model control at this scale.
**The coding check of Qwen3.6 on the ring (2026-12-07; roadmap [R7](roadmap-qwen-product.md#r7-quality-as-a-coding-agent); check only, not a product feature; first run on the ring: 23 of 40, [PERF-361](benchmarks/performance-index.md); with thinking on, [PERF-362](benchmarks/performance-index.md)):** **Scope:** a developer check of how well the ring's answers solve 40 fixed coding tasks ([the check](benchmarks/qwen36-coding/README.md)). **Default:** off; nothing in the product starts it. **Activation:** `python -I docs/benchmarks/qwen36-coding/validate.py` (the tasks and the sandbox), `make_scenarios.py [--variants default,exact] [--tokens 2048] [--think] [--mixed]` (the prompts as scenarios of `qwen-ring-node --scenarios`, at most 40 a run, at most 16,384 tokens each; `--mixed` orders the tasks so that a run cut by its time limit still has every tier), the ring of 16 through the cloud kit (**spends money**; the owner's words, a fresh readiness check and a clean repository first), then `score.py NODE0.json`, which only writes the answers out; `--run-model-code` runs the model's code, **only with the owner's yes each time**. **Deactivation:** do not run it. **Needs:** Windows with WSL (Ubuntu 22.04, `unshare`, `prlimit`, `setpriv`), Python 3.10+ in WSL for the code, the model's tokenizer and `tokenizers` on Windows for the prompts and answers. **Resources and privacy:** the model's code runs in the WSL sandbox only: no network (its own empty network namespace), no Windows drive or WSL mount, `/tmp`, `/var/tmp` and `/dev/shm` fresh and not executable, user `nobody` without new privileges, 2 GiB of address space, files of 16 MiB, 64 processes, 20 s; `validate.py` proves each limit with control programs every run. The checks run in the same process as the code, so a hostile answer could fool its own checks (not leave the sandbox). **Tested:** 2026-12-07, one Windows PC: 258 runs of references, mutants and controls with no problem; the scoring path on 84 made-up answers; a blind solver from the prompts alone passed 40 of 40; the real model on the cloud ring of 16 (default variant, thinking off): 23 of 40, 5 answers cut at 2,048 tokens, about USD 1.5 plus VAT ([PERF-361](benchmarks/performance-index.md)); with thinking on (`--think --mixed --tokens 8192`, a 60-minute unit): 25 tasks reached, the thinking ended in 4, the 4 answers with code not run yet, about USD 4.5 to 4.8 plus VAT ([PERF-362](benchmarks/performance-index.md)); the scoring of thinking answers (only the code after `</think>`; a thinking that never ends is a failure) was rehearsed on 92 made-up answers; drawn as the model card advises (`--variants drawn --think --mixed --tokens 8192`): 22 tasks reached, the thinking ended in 2, no loop, both answers with code pass (2 of 25), about USD 4.5 plus VAT ([PERF-366](benchmarks/performance-index.md)). **Limits:** one answer a task (greedy unless `--variants drawn`), without thinking unless `--think` (with it, greedy thinking mostly runs past 8,192 tokens on these tasks), Python only, 40 tasks of our own (a task or two is noise), not an agent's loop.
**The ring's answers through the original code, token by token (2026-12-07; roadmap [R7](roadmap-qwen-product.md#r7-quality-as-a-coding-agent); check only; run once, [PERF-363](benchmarks/performance-index.md)):** **Scope:** a developer check of whether transformers' own code, on the real Qwen3.6 checkpoint, chooses at every position the token the ring wrote; made for the four thinking answers of [PERF-362](benchmarks/performance-index.md) that end in a loop ([how it is read](benchmarks/qwen36-coding/README.md#the-loops-against-the-original-code-2026-12-07-perf-363)). **Default:** off; nothing in the product starts it. **Activation:** `make_teacher_sequences.py` (the sequences, from the run's records), then the all-layers check's cloud launcher with the environment variable `MESH_REAL_KIND=teacher` set for both its readiness check and its launch (**spends money**: one 32 vCPU / 256 GiB (AMD EPYC 9R14); the owner's words, a fresh readiness check and a clean repository first), then `read_teacher.py teacher.json`. **Deactivation:** leave `MESH_REAL_KIND` unset (the launcher then runs the all-layers check of R6, as before). **Needs:** the R6 kit (Python 3.13 and the pinned wheels on the node, the 72 GB checkpoint brought by the stack). **Resources and privacy:** float32, one layer at a time, every sequence through a layer before the next is built; the result holds the ring's tokens and the original's top 5 at every position (no text other than the prompts and answers already in the repository). **Tested:** locally on a random stand-in of the real layout: against transformers' whole model, log-probabilities within 4.8e-6 and the same top token at 420 of 420 positions; a greedy continuation agrees at 160 of 160; one changed token is found where it is; the node's run from the shipped archive; census tests. On the real checkpoint (2026-12-07, one 32 vCPU / 256 GiB (AMD EPYC 9R14), 8.5 minutes of work, about USD 1.1 plus VAT): the four sequences of 8,192 tokens, no sign of a fault of the engine, the loops held by the original too ([PERF-363](benchmarks/performance-index.md)). **Limits:** teacher forcing says what the original chooses after the ring's own text, not what it would write freely from the prompt; at most 8 sequences of 20,000 tokens; float32 on CPU, not the vendor's own serving stack.
### Tokens drawn on the ring: "sample" in the node program's requests and scenarios (2026-12-07)
**Scope:** `qwen-ring-node --converse` (requests `append` and `turn`) and `--scenarios` (key `"sample"`); library `mesh_engine::choice` (`Choice`, `draw_token`), `Qwen36Node::set_choice`, `Qwen36Conversations::take_up` (its new last argument), `ring_choose`; the commands between the nodes carry it (6 whole numbers after a reply's and a turn's stops). **Default:** the likeliest token, as before: a request or scenario without `"sample"` writes exactly what it wrote. **On:** `"sample": {"temperature": T, "top_k": K, "top_p": P, "seed": S}`, all four (T 0 to 2, K 1 to 64, P above 0 to 1, S a whole number below 2^64); anything else is refused with words that say so. It holds for that request (or scenario) only, and for every user of a scenario of several. **How:** each node takes the K best of its share of the head's logits, the butterfly merges them into the K best of the whole vocabulary (ties: the lower token), and every node draws one: temperature, then top-k, then top-p (kept while the mass before a token is below P), then the first token whose cumulative weight passes a uniform number made from the seed and the token's position (splitmix64); the exponential is the engine's own (Cody-Waite reduction and a 16-term series), so that nodes on different systems draw alike. T of 0 or K of 1 is the likeliest token, by the plain argmax exchange. **The same tokens with drafts:** drafts are verified by equality with the token drawn at their position, so a drafted round, the draft head's, copied drafts and several users writing together write the very tokens of one token at a time (tests below). **Not done:** penalties of any kind, `min_p`, more than 64 candidates. A `together` request (measurement only) writes each conversation with the setting of its last turn. **Resources:** K pairs of 8 bytes a row in each step of the choice's butterfly instead of one (160 bytes at K 20), and a local top-K over the node's share of the vocabulary (about 15,500 logits a row on 16 nodes); its own work about 3 us a row of 62,080 logits on one node ([PERF-364](benchmarks/performance-index.md)); on the ring of 16 no cost in speed over the first 1,024 tokens ([PERF-365](benchmarks/performance-index.md)), and about 9 % over thinkings of up to 8,192 tokens, where a round took the same time but wrote fewer tokens (fewer drafts read, fewer copies; [PERF-366](benchmarks/performance-index.md)). **Interactions:** the result of a scenario says its `"sample"` (null for the likeliest); scenarios are compared between nodes at the start like every other setting. **Tested:** unit tests of the draw (200,000 draws in 4 settings follow the reference probabilities; the exponential within 2e-15 of the library's; ties; merging in either order; seed and position), the command's round trip, `drawn_tokens_are_the_same_with_drafts_and_on_every_node` (rings of 1, 2, 4 and 8, with split attention; the same seed the same tokens, another seed and greedy other tokens, drafted rounds with spoiled drafts the tokens drawn one at a time), `turns_that_draw_write_what_each_writes_alone` (three conversations, two drawing and one greedy, served together on rings of 2 and 4, with forced drafts and drafting together), `every_node_draws_what_the_whole_vocabulary_gives` (rings of 1 to 8, five kinds of logits, rows drawing differently in one call: the token of the draw from the whole vocabulary's list on every node), and `check_real_ring.py` on real node processes (random weights with the whole vocabulary: 46 of 46 checks on 2 nodes and on 4 with `--radix 2`, 8 of them on drawing: the same seed the same tokens and another seed others, 8 + 8 + 16 at a time the 32 of once, the same draw after going back, greedy again after a draw, `top_k` 65 refused, an answer drawn 5 tokens at a time through the interface equal to the draw of reading everything). The draw's own work on one node: about 3 us a row of 62,080 logits more than the largest logit ([PERF-364](benchmarks/performance-index.md)). **Not tried:** a ring mixing Windows and Linux nodes (the real model on the ring of 16, emulated 1 Gbit/s, in PERF-365: the 16 nodes agreed on every drawn token).
### The PC's key on the ports where programs ask (2026-12-06)
Roadmap [R1](roadmap-qwen-product.md#r1-security). **Scope:** the supervisor's address people ask at (`qwen-ring-supervisor`, library `mesh_peer::supervisor::door`), the conversation port of `qwen-ring-node`, and in `apps/ring-chat` the HTTP interface, its link to the ring and the coding agent's launcher (`pi/run_pi.py`); library `mesh_peer::ring_access` (`local_key`, `login`, `greeting`, `end_refused`) and `apps/ring-chat/local_key.py`. Not `nemotron-ring-node`, whose port still takes requests from any program. **What it is:** one key a user account, 64 hexadecimal digits in a file that only that account reads (Windows `%LOCALAPPDATA%\mesh-moe\local-key`; elsewhere `$XDG_DATA_HOME/mesh-moe/local-key`, else `~/.local/share/mesh-moe/local-key`, file mode 0600 and folder 0700), made by whichever of the programs starts first (written beside and linked into place, so programs starting at once end with one key) and read by the others. A program shows it as the first line of a connection, `{"key": "..."}`, which nothing answers; a port that has the key answers a connection that did not show it, or showed another, with one line `{"error": ...}` and ends it, and passes nothing of it on. It is not the ring's secret, and it never goes to another PC.
**Default and how to turn it on or off.** *Supervisor:* **on** (the file above is made if there is none); `--local-key-file FILE` names another file, `--no-local-key` turns it off; node 0 of its rings is started with the same key (`--converse-key-file`) and the supervisor offers it, and node 0's own port, a free port of this PC that changes with each ring, takes the key too. A status request needs it too. *Node started alone:* **off**; `--converse ADDRESS --converse-key-file FILE` on every node (made in FILE if there is none); a login offered to a node without a key is left out and not run. *Interface* (`ring_chat.py`): **on**: callers must send it as `Authorization: Bearer KEY` (401 otherwise, and nothing is asked of the ring), it is offered to the ring's port on every connection, `--key-file FILE` names another file, `--no-key` turns both off, and `RING_CHAT_KEY` (`--key-env`) names another key for the callers (the ring still gets the PC's). *The agent's launcher* reads the file (`--key-file FILE`) and gives pi the key as `RING_PI_KEY` (or the value of `RING_CHAT_KEY`), so nobody types it. **Prerequisites:** the same build on both ends (an interface of before talks to a port with the key and is refused with the words "takes the PC's key first"); Windows or Unix. **Interactions:** the ports still refuse anything that is not a line holding a JSON object (a web page's request); the key is checked before the request line is run and before a supervisor waits for a ring; a connection left open keeps its key for as long as it lives; the interface's second connection (the ring's number, the probe of `/ring/status`) offers it too. **Resources:** one line of about 80 bytes at the start of a connection, nothing on the datagram path between nodes; its cost to a request and to the ring's speed is NOT measured. A refused connection is held for up to a second after its line of error while what it already wrote is read and dropped (a connection closed over unread lines is reset, and on Windows a reset took the line of error with it: seen, in the first Python test of this change). **Privacy:** the file is plain text, readable by the account and by administrators; the key is in the environment of pi's process (`RING_PI_KEY`) and so visible to the account's other programs; the node's log says each refusal, with no key in it.
**Tested (2026-12-06, one Windows PC):** `ring_access`'s 9 unit tests (key made once and read after, 8 threads ending with one key, login read, the four answers of a port with a key and of one without), the door's 3 more (before the key, the wrong key, the right key with the request in the same write and in another, the door offering the key to a node that wants it, a refusal whose request arrives a moment later) of 42 of the supervisor's; the interface's 10 Python tests ([test_ring_chat.py](../apps/ring-chat/test_ring_chat.py), `ThePCsKey`) against a stand-in ring with a key: the key file, a ring that refuses a link without the key, a supervisor's status, the interface's probe (without the key it showed the ring as gone: found and fixed by this test), the program run as `ring_chat.py` with and without a key and with another key for callers; the whole suite of the interface 74 of 74 (about 2 minutes). On the real programs (release builds, random stand-in): [qwen36-local-key-local.py](benchmarks/qwen36-local-key-local.py), two nodes by hand: 12 of 12 checks (a ring without a key answers and leaves a login out; with a key a request alone, another key and a key of 63 digits are each answered by one line of error and the end of the connection, the words arriving even when the request was written 0.2 s later; the right key, in capitals, in one write or two, gets the tokens of the ring that has none; a file that is no key stops the node and is not replaced), and `qwen36-supervisor-local.py --pcs 4`, four supervisors with the key asked at their address: the same steps as before, a PC lost while the ring wrote, back, both of a pair, the PC people ask from, and every ring wrote the tokens a ring of its size started by hand writes ([raw output](benchmarks/qwen36-local-key-local.txt)). And [check_supervisor.py](../apps/ring-chat/check_supervisor.py), the whole chain with the key (supervisors with it, the interface offering it to them and asking the account's own of its callers, pi's launcher sending it): 14 of 14 ([run 4 of the output](benchmarks/ring-chat-supervisor-check.txt)). **Limitations:** a program that runs as the same account reads the file as well, so this keeps out another account's programs and anything that only knows a port number, not malware of the user; it does not protect traffic between PCs (the interface listens on loopback only) nor allow several users on one interface, each with a key of their own (needs TLS and a key a user: **open**); the file is read when a program starts, so a key replaced while programs run is not noticed (delete the file and start them again); on Windows the file's rights are those of its folder (the default one is in the user's profile) and are not checked; no limit on wrong keys tried (a local program can try about as many a second as it can connect); node files and saves are not covered (R1, R8).
## ring-chat: the OpenAI chat protocol on the Qwen ring (2026-11-29; experimental)
**Scope:** `apps/ring-chat`, a separate Python program beside `qwen-ring-node --converse` on the first node's PC (or
[behind the supervisor](#ring-chat-behind-the-ring-supervisor-2026-12-06)); not part of the Rust build or of any CLI
command of the product. **Default:** off. **On:** start every node with
`--converse 127.0.0.1:PORT`, then `python ring_chat.py --model FOLDER --ring 127.0.0.1:PORT`; programs point at
`http://127.0.0.1:8080/v1` with the PC's key as the key. **Off:** stop it. **Prerequisites:** Python 3 with `tokenizers` and `jinja2`; the model
revision's `tokenizer.json` and `chat_template.jinja`. **Options** (`--listen`, `--context`, `--max-tokens`, `--chunk`,
`--save-instructions` off by default and needing `--state-dir` on the nodes, `--slots` (4 by default: [several requests at once](#several-requests-at-once-ring_chatpy---slots-n-2026-12-06-roadmap-r4)), `--key-file`, `--no-key`, `--key-env`, `--name`, `--sample` (`model` by default: [tokens drawn](#tokens-drawn-as-the-model-card-advises-ring_chatpy---sample-model-2026-12-07-roadmap-r7)), `--no-loop-brake` ([the loop brake](#the-loop-brake-a-thinking-that-goes-round-in-circles-is-closed-2026-12-07-roadmap-r7), on by default); **a key is asked of callers by default since 2026-12-06**: [the PC's key](#the-pcs-key-on-the-ports-where-programs-ask-2026-12-06)) and what it does and
does not do: [its README](../apps/ring-chat/README.md). **`--context`: 262144 by default since 2026-11-30**, the model's
own and the node program's longest (the owner: nothing is turned on by hand; [PERF-277](benchmarks/performance-index.md));
`--context N` (1024 to 262144) makes it shorter. It is a limit, not memory taken at the start. The longest prompt taken
leaves room for a one-token answer, one token under the node program's own limit. **`--max-tokens`: none by default
since 2026-12-07** (it was 8,192, the interface's own limit, not the model's or the ring's): an answer of a request that
asks no `max_tokens` ends where the model ends it, at the latest when the context is full; `--max-tokens N` sets a limit
for such requests, and a request that asks more than the room left gets the room left ([its README](../apps/ring-chat/README.md#how-long-an-answer-may-be));
`run_pi.py` gives pi the context as its longest answer unless told otherwise. **No option:** a stream sends a
waiting line when for 15 s there is nothing to show (a tool call is given whole, when closed; pi gives up on a stream
silent for 300 s), and a prompt is read 1,024 tokens at a time, the instructions too (they were one request until
2026-12-02), with a line after each piece (with `--slots` above 1 a prompt is read in the request's first turn, with no line after each piece). **Interactions:** it holds the node's connection (one for each slot and one more shared, with `--slots` above 1), so other
programs wait; tokens are drawn as the model card advises unless `--sample greedy`; on 4 nodes or more with an integer wire (the ring's
default, which it chooses) a text read in pieces can give other tokens than read at once (`--radix 2` or `--exact` do
not). **Resources and privacy:** loopback only, refuses web pages, optional key, no text in its log; the nodes hold the
conversation (the attention's cache, with the node program's defaults, about 213 MB a node at 262,144 tokens on 16
nodes and about 1.4 GB where the ring cannot split it, [PERF-273](benchmarks/performance-index.md)), and saved
instructions are readable files on every node. Preparing a request of 259,000 tokens took the interface about 1.3 s
before the ring is asked (0.5 s at 65,000; one laptop, five readings). **Tested:** on one Windows PC with stand-ins (63
tests; the real ring program with a small random checkpoint on 2, 4 and 8 processes, and after security step R1 on 2 and
4) and **with the node program of
commit `f45b121` (4 processes, a small random checkpoint, its own defaults): a conversation of 259,000 tokens read and
answered in about 1,500 s, the next request reading its 17 new tokens, a request of 262,142 tokens (the longest taken)
answered with one token, one token more refused by the interface and the node's own refusals, and going back 2,663 tokens
at that length writing the same tokens** (`check_long_context.py`, [raw
numbers](benchmarks/ring-chat-long-context-4-nodes.json); the speeds are the stand-in's, not the model's). **Never run
with the real model or on a network; the ring's speed at that length is not measured.**
### Keeping conversations on disk: `ring_chat.py --save-talks` (optional)
**Scope:** `apps/ring-chat`, over the ring program's `save` and `load`. **Default:** off (a restart or another
conversation in between reads everything again). **On:** `--save-talks FOLDER`, every node with `--state-dir DIR`;
`--save-every N` (default 2048 tokens) and `--save-slots N` (default 4 names, reused). **Off:** leave it out. **Platform:**
tried on Windows only. **Prerequisite:** a node program from commit `acfb55d` or later
([PERF-274](benchmarks/performance-index.md): earlier ones could load files of two savings and write wrong tokens, or
lose the ring over a slow disk; their files are refused). **What it does:** saves after an answer when no request is waiting and enough is new, at a stop
with Ctrl+C, and before a request that would drop a long held conversation; takes the longest save back that a request
begins with. **Interactions:** one `ring_chat.py` a folder; a request arriving during a save waits; independent of
`--save-instructions`; saves of other node settings, model or chat template are not used, nor are saves of node
programs from before [PERF-277](benchmarks/performance-index.md). **Resources:** a name holds up
to a whole conversation on every node, at 262,144 tokens 213 MB with the node program's defaults on 16 nodes and about
1.4 GB where the ring cannot split the attention (about 0.9 and 5.5 GB a node for 4 names), up to about 22 GB a node
for 4 names with `--cache f32` and whole attention; room for one more file while one is written. A save took 1 to 23 s
at that length on one laptop's disks ([PERF-273](benchmarks/performance-index.md)); **on the ring's disks not
measured**. A node that stops during a save or a load is noticed up to 600 s later. **Privacy:** conversations,
unencrypted, on every node's disk and in `FOLDER`, until overwritten; nothing is deleted. **Limits:** only a save's end
can be used, so a change before it reads everything again; nothing is saved while a prompt is read or an answer written;
a save that fails costs its name, even where the nodes kept the earlier file. **Tested:** 16 tests against the stand-in
ring, a resumed pi session, and the real ring program with a
small random checkpoint on 2, 4 and 8 processes, every node restarted
([README](../apps/ring-chat/README.md#keeping-conversations---save-talks)).
### Several requests at once: `ring_chat.py --slots N` (2026-12-06, roadmap R4)
**Scope:** `apps/ring-chat` (`ring_chat.py`, `slots.py`; see its [README](../apps/ring-chat/README.md#several-requests-at-once---slots)); nothing in the Rust build. **Default:** **on, `--slots 4`**: the interface answers up to 4 requests at once, each with a conversation of its own on the ring. **Off:** `--slots 1`, the single conversation of before (the ring asked exactly as before, never with `turn` or `conversation`); N is 1 to 8, other values are refused. **Prerequisites:** for N above 1 a first-node program that serves the turns of several connections together ([PERF-324](benchmarks/performance-index.md); `qwen-ring-node --converse`, also as the supervisor starts it) and at least N conversations held by the nodes (`--conversations`, 8 unless told, the same on every node); a node that holds fewer refuses the conversation that does not fit and that request fails with its words; a node program that does not serve turns was **not tried**: use `--slots 1` with it. **What happens:** a request goes to the idle slot that reuses most of its ids, else an empty slot, else the one idle longest (its conversation is replaced), else it waits for one, with a `: waiting for the ring` line every 2 s in a stream and the caller forgotten if it leaves. Writing and reading go as turns beside each other; saved points, going back, starting again, saves and loads go through one connection shared by the slots and wait for the turns under way; the saved point after an answer is taken only if the ring is free at once, else that answer has none and going back to it reads again from an earlier point. **Interactions:** with `--save-talks` all slots share the names (`--save-slots`, default 4; twice `--slots` keeps two saves of each conversation), one save or load at a time, and a conversation's latest save is not overwritten while another name is free; `GET /ring/status` gains `slots` and `working` (`now` is the oldest request and `context_held` the largest conversation, not the sum), and the administration's restart, save and delete need every slot idle and sum their numbers; `/ring` still shows `now` and `context_held` only; a ring that ends fails the requests under way and the next ones succeed; what every idle slot believed it held is dropped when a ring ends or is replaced. **Resources and privacy:** one connection to the ring for each slot and one shared; the nodes hold each conversation's caches (memory grows with the conversations held, as with `--conversations`; the interface's own overhead is **not measured**); nothing new on disk or the network beyond the saves. **Measured:** nothing: this is a correctness change and **no speed is claimed** (the speed of several users on a ring is the nodes', [PERF-324](benchmarks/performance-index.md) and the entries after it). **Tested:** 106 stand-in tests (31 new: the gate, the choice of slot, 2 and 4 conversations at once each reusing its own, two requests of one conversation at once, replacement, cancellation, a ring ending and being replaced, going back, saves per slot, `--slots 1` identical to a plain conversation, `--slots 0`, `9` and `-1` refused; run again by me after the work: 106 pass, 1 skipped), `test_pi` 16 of 16, `check_real_ring.py` 38 of 38 and `check_supervisor.py` 16 of 16 (those two as the interface's author ran them: the supervisor check builds a plain conversation, so it does not exercise the slots), a scratch trial on two real nodes with 4 slots (2 and 4 requests at once said what each says alone; 19 of 21 checks, the two failing ones comparing with reading everything from the start, where a plain conversation that goes on differs in the same cases: probably the ring's rounding of texts read in other cuts, cause not isolated, random weights), and [`check_supervisor_slots.py`](../apps/ring-chat/check_supervisor_slots.py) against the **real supervisor with four real nodes** on one laptop ([output](benchmarks/qwen36-slots-supervisor-check.txt), 10 of 10: the status shows 4 conversations; 4 requests at once all answered whole and 4 seen at work together; 4 continuations at once each reading only what is new; a PC lost while two requests were written told to both callers and to nothing else; 4 requests at once answered after the ring was formed again). **Not tried:** the real model, a network, two PCs, more than 4 slots on a real node, `--save-talks` on a real node with several slots, nodes started with `--conversations` below `--slots`, a node program that does not serve turns. **Known limits:** what is new in a request is read in its first turn, so it cannot be cancelled while read and gives no per-1,024-token comment lines; going back and saves briefly stall the other slots; the saved point after an answer is skipped when others are served; no point is taken after the instructions in turn mode; a continuation whose previous request is still in flight goes to another slot and reads again; a side request (a session's title) can still throw a conversation out when every slot holds one; the interface's slots must not exceed the nodes' `--conversations`.
### The loop brake: a thinking that goes round in circles is closed (2026-12-07, roadmap R7)
**Scope:** `apps/ring-chat` (`loop_brake.py`, used by `conversation.py`; see its [README](../apps/ring-chat/README.md#a-thinking-that-goes-round-in-circles)); nothing in the Rust build, the node program or the ring's arithmetic. **Default:** **on**, for the thought of every request with thinking on (the chat's default) and for every answer. **Off:** `ring_chat.py --no-loop-brake` (for trials; the log says so at the start); there is no per-request switch. **Why:** with thinking on and greedy choice, 3 of 25 thinkings of the coding check wrote one block again and again to the 8,192-token limit ([PERF-362](benchmarks/performance-index.md)), and the original model holds the same loops ([PERF-363](benchmarks/performance-index.md)): the loops are the model's under greedy choice, not our engine's. **What it does:** the thought is watched token by token as it is written; when its last tokens are one block written three times in a row (a block of 1 to 2,048 tokens, the copies together at least 64 tokens), the interface, after the piece being written (`--chunk`, 16 tokens), gives the ring 25 tokens: the words the model's makers use to stop a thinking ("Considering the limited time by the user, I have to give the solution based on the thinking directly now.", [Qwen3 technical report](https://arxiv.org/abs/2505.09388), section 4.3; there followed by `</think>.`, here by the chat template's own `\n</think>\n\n`), and the model writes its answer after them. Once a request. **The answer too, since the same day** (after the thought, or without one; tool calls included), because it no longer has a default limit (`--max-tokens`, above): with a higher bar, the three copies together at least 1,024 tokens, since an answer may repeat on purpose; then the writing stops after the piece being written, with `finish_reason` `"length"`, and nothing is added. **Interactions:** the closing words are part of the thought the caller gets (`reasoning_content`, streamed) and of the history the ring holds, so a continuation reads only what is new; they count in `completion_tokens` and against `max_tokens`, and if the limit leaves no room for them and one token more nothing is done; a stopped answer is kept as written, as one cut at a limit; with `--slots` the words go as a turn of the request's own conversation; `GET /ring/status` gains `interface.loop_brake`, `totals.loops_closed` and `totals.loops_cut`, `/ring` shows the counts when one is not zero, and the request's log line says the block's length (numbers only). **Resources and privacy:** 3 to 4 microseconds of Python a token watched on one laptop (three readings over 227,834 and 229,482 recorded tokens); 25 tokens read by the ring once a thought is closed; memory of a few positions a token; no text in the log. **Tested:** the rule over the tokens the real ring wrote ([check_loop_brake.py](benchmarks/qwen36-coding/check_loop_brake.py), [record](benchmarks/qwen36-coding/loop-brake-check.json)): it fires on the three exact loops of PERF-362 at the third copy of each block (t35, a block of 73 tokens, after 4,595 tokens of thought; t06, 116, after 7,982; t26, 374, after 6,177) and on none of the other 22 thinkings nor any of the 44 answers with code (40 without thinking of PERF-361, 4 after a finished thought of PERF-362), not even with the thought's lower bar; those that did not loop never had more than 2.05 copies of a block over 32 tokens or more. 10 stand-in tests (the rule alone; a looping thinking closed and answered, plain and streamed, the next turn reusing it, the count; off, for thought and answer; a short repeat in an answer left alone; no room under `max_tokens`; with 4 slots beside another request, and off; a looping answer stopped, with and without thought, and continued). **Not known / limits:** whether the model answers well after the brake is **not measured** (no ring with the real model was run with it; the makers measured stopping on Qwen3, not Qwen3.6 and not after a loop); no real answer was seen to loop, so the answer's bar was tried on the stand-in only; a thinking that rewrites the same thing with small changes (t22) is no exact loop and is not stopped; a thinking that is long without looping (17 of 25 in PERF-362) is left alone, as the owner asked.
### Tokens drawn as the model card advises: `ring_chat.py --sample model` (2026-12-07, roadmap R7)
**Scope:** `apps/ring-chat` (`sampling.py`, used by `ring_chat.py`; `conversation.py`, `slots.py` and `ring_link.py` carry it; see its [README](../apps/ring-chat/README.md#how-the-tokens-are-chosen---sample)), the node program's `"sample"` ([below](#tokens-drawn-on-the-ring-sample-in-the-node-programs-requests-and-scenarios-2026-12-07)) and the engine's draw (`mesh_engine::choice`). **Default:** **on** (`--sample model`) since 2026-12-07: the owner asked that its cost be measured before it is used, and on the ring of 16 it cost nothing measurable in speed over the first 1,024 tokens ([PERF-365](benchmarks/performance-index.md)); over long thinkings it costs about 9 % of the speed, and none of 22 ended in a loop against 3 greedy ([PERF-366](benchmarks/performance-index.md)). **On:** nothing to do (or `--sample model`). **Off:** `--sample greedy`: the ring takes the likeliest token and a request's `temperature`, `top_p`, `top_k` and `seed` are ignored, as before 2026-12-07; with `model` a request may also ask `temperature: 0` for itself. **What it does:** with thinking, the card's setting for precise coding tasks (temperature 0.6, top-p 0.95, top-k 20, no presence penalty); without thinking, temperature 0.7, top-p 0.8, top-k 20 (the card adds a presence penalty of 1.5, not applied). A request's own `temperature` (0 to 2), `top_p` (above 0, at most 1), `top_k` (1: the likeliest; 0 or less, or above 64: 64) and `seed` (a whole number, modulo 2^64) replace them; other values are refused with 400 before the ring is asked; a request without a seed gets a new random 64-bit one. **Not applied:** presence, frequency and repetition penalties, `min_p` (0 on the card), `logprobs`. The card's thinking setting for general tasks (temperature 1.0, as `generation_config.json`) needs a presence penalty of 1.5, so the coding one is used. **Same text with or without drafts:** a token is a function of the probabilities at its position, the seed and the position, so the drafts the ring verifies, the pieces an answer is asked in (`--chunk`), other requests beside it (`--slots`) and going back change no token. **Interactions:** the loop brake still watches; the log line of a request says the setting (numbers, no seed, no text); a node program from before 2026-12-07 refuses a request with `"sample"` (use `--sample greedy` with it); the stand-in ring writes its texts whatever is asked. **Resources and privacy:** the interface's cost is a dictionary a request; the ring's is in the node paragraph below; nothing new on disk or in the log. **Cost on the ring:** **none measurable in speed over the first 1,024 tokens, about 9 % over long thinkings**: on the ring of 16 (emulated 1 Gbit/s, drafts on), 20 coding tasks with thinking, each written greedy and drawn one after the other, 1,024 tokens each: 56.6 tokens a second greedy, 56.5 drawn; drawn against greedy within each task a median of 1.002 (0.91 to 1.16), slower in 10 of 20; drafts taken 76.1 and 76.0 in 100 ([PERF-365](benchmarks/performance-index.md)). The estimate before it (92.8 to 93.5 right drafts taken in 100 with the thinking setting, [PERF-364](benchmarks/performance-index.md)) did not foretell the speed: drawing also takes drafts that are not the likeliest token (a hypothesis, not measured). Over thinkings of up to 8,192 tokens (22 coding tasks, the cloud network, drawn in one launch against PERF-362's greedy answers in another): 51.5 tokens a second drawn, 56.4 greedy, each task's drawn/greedy a median of 0.911; a round took the same time but wrote 2.23 tokens against 2.47, with fewer drafts read (1.59 against 1.83) and fewer tokens from copies (13 against 17 in 100); that drawn text repeats itself less is a hypothesis ([PERF-366](benchmarks/performance-index.md)). **Loops:** none of those 22 drawn thinkings ended in a loop, against 3 greedy; the thinking ended within 8,192 tokens in 2, against 3. **Tested:** 7 stand-in tests (`--sample greedy` ignoring a request's setting; the card's settings with and without thinking; a request's own, `temperature: 0` and `top_k: 1` greedy, `top_k` 0 and 100 taken as 64, a negative seed taken modulo 2^64; one seed for every piece of an answer, a new one for each request; 6 refused values with nothing asked of the ring; the stand-in refusing what the node refuses; the setting carried by each turn with 2 slots; `ring_chat.py` run as a program, drawing by default and not with `--sample greedy`) and `check_real_ring.py` on the real node program (46 of 46 checks on 2 and 4 nodes, below). **Not known:** whether drawn answers pass more coding tasks (the 2 drawn answers of PERF-366 that ended pass; greedy's code not run), a paired long run (both ways in one launch), answers without thinking on the ring. On the real model: the speed run of PERF-365 and the long run of PERF-366 (the 16 nodes agreed on every drawn token in both).
### pi, a coding agent on ring-chat (optional)
**Scope:** `apps/ring-chat/pi`: the pin of pi 1.7.0 (MIT, not part of the repository), an approval gate and a launcher.
**Default:** off, not installed. **On:** install once with `npm ci --ignore-scripts` on its `package.json` and
`package-lock.json` in a folder of your choice, then from the working folder `python .../pi/run_pi.py --pi FOLDER`.
**Off:** quit pi; delete the folder to remove it. **Prerequisites:** Node.js 22.19 or newer, about 120 MB, `ring_chat.py`
running. **`--context`: 262144 by default**, to be the same as `ring_chat.py`'s. **Behavior and limits:** [the README](../apps/ring-chat/README.md#pi-a-coding-agent-on-it): commands, writes
and changes wait for a yes; reading inside the working folder does not; **the gate is not isolation**; sessions stay on
disk. **Tested:** 16 tests of pi on the stand-in ring (over its RPC lines, 8 of them of `/ring`, 3 of those in its
terminal on Windows), two at the context's end (pi summarizes before it is full, and when the interface refuses a
request that does not fit, then goes on), and **pi on the node program of commit `f45b121`** (4 processes, the small random checkpoint): 15 long messages up to
253,000 tokens, then pi's request for a summary, 204,212 tokens read from nothing in 1,138 s with pi still connected
(`check_pi_long.py`, [raw numbers](benchmarks/ring-chat-pi-summary-4-nodes.json); a random model cannot finish a
summary, so one that succeeds was tried only against the stand-in ring). **The wait for a summary at a long context is
long:** its request is read from nothing, short where the conversation is mostly tool results (pi cuts them to 2,000
characters), nearly the whole conversation where it is mostly messages. pi's terminal screen was used with keys typed
only on Windows (the tests of `/ring`, below). **Never run with a real model.**
### The ring's administration screen: `/ring` in pi, `GET /ring/status`, `POST /ring/admin` (2026-12-05)
**Scope:** `apps/ring-chat` only (the interface and `pi/ring_screen.ts`); no change to the node program or the
supervisor. **Default:**
there whenever `ring_chat.py` runs and pi is started with `pi/run_pi.py`; nothing to set. **On:** type `/ring` in pi.
**Off:** `Esc` or `q` closes it; nothing runs for it while closed (there is no option to remove the two requests).
**Prerequisites:** those of ring-chat and pi; a node program that takes turns (PERF-324 on), else the screen says the
ring is silent. **What it shows:** whether the first node answers; the request at work and those waiting; the tokens
held of the context; the last request and the last 20; totals; saved conversations; failures; under a supervisor, the
ring and the PCs ([below](#ring-chat-behind-the-ring-supervisor-2026-12-06)), and each node's memory, messages sent again
and drafts taken ([below](#what-a-node-says-of-itself-memory-messages-sent-again-drafts-2026-12-06-roadmap-r42); added
2026-12-06; without a supervisor the node program alone does not tell them). **No text of any conversation.** **Actions**, each asked with No
preselected, only while pi's agent is idle and the ring is free: start the conversation again; with `--save-talks`, save
now and delete the saves (each saved name is written over with an empty conversation on the nodes of this ring, then the
list on this PC is removed; files of rings of other shapes, saved instructions and pi's sessions stay; the disk is not
wiped). Starting or stopping the ring is not there. **Interactions:** an action while a request is at work is refused;
a request waits for an action to end; the agent's approval question closes the screen. **Resources and privacy:** while
open, one `GET /ring/status` a second; at most one probe line every 2 s on a second connection to the ring's address; both
requests have the chat requests' protections (loopback, no web page, the PC's key), and **any
program of this account that may send chat requests may also delete the saves.** **Details:**
[README](../apps/ring-chat/README.md#the-administration-screen-ring). **Tested:** see
[the README's list](../apps/ring-chat/README.md#tested-2026-11-29-to-12-07-one-windows-pc); one Windows PC, the
stand-in ring and the node program with a small random checkpoint. **Not tried:** the real model, two PCs, a ring of
16, pi's terminal on Linux.
### ring-chat behind the ring supervisor (2026-12-06)
**Scope:** `apps/ring-chat` (the interface and `/ring`) where `--ring` is the `--converse` address of a
`qwen-ring-supervisor`; no change to the supervisor or the node program. **Default:** nothing to turn on: the interface
finds out what answers with one line on a second connection (`{"supervisor": "status", "turn": -1}`: a supervisor
answers with its status, a first node alone refuses it, changing nothing). **On:** one supervisor on every PC, `--converse
127.0.0.1:PORT` on the PC asked from, `python ring_chat.py --model FOLDER --ring 127.0.0.1:PORT` there. **Off:** start the
ring by hand as before. **Prerequisites:** the supervisor of [PERF-352](benchmarks/performance-index.md) or later.
**What changes:** before every request, save and administration action the interface checks that its connection is open
and the ring's number the one it holds the conversation on (a second status line on a second connection; with a first
node alone it is asked once a connection); a ring that ended or was replaced has read nothing, so what was believed held
is forgotten and the request is read from the beginning (or a save taken back). The supervisor's two errors that end a
connection (the ring ended before the answer was complete; there is no ring to ask) are taken as that, also during a save
or a take-back, not as a refusal that leaves the ring as it was. **A failed request is not asked again by the
interface.** A streamed answer gets a comment line each time 15 s pass with nothing from the ring (also with a first node
alone), and the interface waits up to 62 minutes for a line of the ring (18 until 2026-12-06), because the supervisor lets a
request wait up to an hour for a ring that is on its way ([PERF-353](benchmarks/performance-index.md)); a first node
alone that froze with the connection open would be given up only then. `/ring` shows the ring (stands, being formed, none, first node on another PC;
number and size) and each PC (name, address, place, node's state, files held and lacking, time not heard, the PC that
decides, the copy under way); `GET /ring/status` has them as `supervisor`. **Interactions:** saves need `--state-dir`
(give the supervisor `-- --state-dir FOLDER`); a ring of another size does not take them back. Actions are offered only
while a ring stands. **Resources:** one or two status lines of a few KB a request on loopback. **Privacy:** the PCs'
names and addresses go to whoever may ask the interface (loopback, with the PC's key) and a failure's words in its log may
name a PC; the supervisor's own address takes requests from programs that offer the PC's key first. **Tested:** 8 tests against a stand-in
supervisor, one pi test of the screen, and [check_supervisor.py](../apps/ring-chat/check_supervisor.py) against the real
supervisor and node program (4 supervisors on one laptop over loopback as 4 PCs, a small random checkpoint, shortened
waits): 14 of 14 ([output](benchmarks/ring-chat-supervisor-check.txt)). With the node program alone, as before:
`check_screen.py` 21 of 21 and `check_real_ring.py` 38 of 38, on 2 processes. **Not tried:** the real model, separate PCs, a
network, the supervisor's own waits, more than 4 PCs, Linux. **After the merge into the work branch (2026-12-06)**, with
the supervisor of [PERF-353](benchmarks/performance-index.md): `check_supervisor.py` 14 of 14 and the 80 unit tests of
the interface and of pi. **Known limit:** while files are copied `/ring` says the ring is being formed, with the
supervisor's reason; it does not yet show the copies PC by PC.
### What a node says of itself: memory, messages sent again, drafts (2026-12-06, roadmap R4.2)
**Scope:** the node program (`qwen-ring-node`), the supervisor (`qwen-ring-supervisor`, beats and status), the chat
interface and `/ring`; the Nemotron node says nothing of itself. **Default:** on, nothing to turn on and no switch to
turn it off. **What happens:** every 5 seconds (`node_status::EVERY`; the node's loop comes round at least once a second,
also while it waits) a node writes one line of its log, `node N: status mem_mb=… sent=… resent=… drafts=… taken=…`:
the memory of its program that is in the PC's RAM (the working set on Windows, `VmRSS` on Linux; where mapped files
are held it includes their resident pages), the messages its links sent since it began and the times one was sent again
after no acknowledgement came in time (a message may be sent again more than once, so the second number may pass the
first), and the drafts the model read since it began (copied ones and the head's, rounds of one conversation and of
several written together) and those it took. The supervisor of the same PC reads the line from the log it already
follows, keeps the last one and sends it in its beat (37 bytes more; with 16 PCs a beat is 839 bytes of the 1,200 it
may be, 802 before; the beats' magic is now `MSU3`, so supervisors of an earlier build do not hear these ones, nor these
them); `{"supervisor": "status"}` gives it as `stats` of each PC in the ring (`memory_mb`, `links_sent`, `links_resent`,
`drafts`, `drafts_taken`; null for a PC outside the ring, for a node that has not spoken yet and once its node has
ended), `GET /ring/status` passes it on and `/ring` shows it: on each PC's line, and under the PCs the least and most
memory (and where), the messages sent and sent again in all (and the PC with most of them), the drafts read and taken.
**Without a supervisor** (a node program started by hand) the line is in the log but nothing reads it: the screen says
that the node program alone does not tell these. **Prerequisites:** a supervisor of this build on every PC, and the
node program it starts. **Interactions:** none with the options of the ring; the drafts are counted whatever the way
they were made (`--no-copy-drafts` and the like change the numbers, not the counting). **Resources and privacy:** a line
of about 65 bytes every 5 seconds in each node's log (about 1 MB a node a day; a ring that runs for days has a log that
size), 37 bytes in each beat, and numbers only: no text, no file name, no address. Making the line takes the node's
thread about half a microsecond for each of the two calls (measured, one laptop: [PERF-354](benchmarks/performance-index.md)); **the effect of the line on a ring's speed was
not measured** (no switch exists to compare with and the calls are 1 microsecond every 5 s). **Tested:** 5 unit tests of
the line and the memory call, the beat (a round trip of it and the 16-PC size), one engine test of the drafts counted
(on rings of 1 to 8 nodes, split or not, copied drafts and the head's, the same numbers on every node) and a count
inside the test of conversations written together, one test of the interface passing the numbers, one of the screen
(75 tests of the interface and 16 of pi pass); and [the supervisor trial](benchmarks/qwen36-supervisor-local.py) of 4 supervisors on one laptop over
loopback with the real node program and a small random checkpoint (every node of rings of 2 and 4 said its status within 5.6 s of a request, 7 checks, [output](benchmarks/qwen36-supervisor-status-local.txt); `check_supervisor.py` with the interface and pi's terminal: 15 of 15, [output](benchmarks/ring-chat-supervisor-check-status.txt)). **Not tried:** separate PCs, the real
model (the stand-in has no draft head, so its drafts are always 0 and the drafts' numbers are checked only in the engine
tests), a Linux node's memory, 8 or 16 PCs, a ring left running for days, a node that spends so long in one step that
its line is late (the line is written between steps: a step that lasts minutes, such as a very long read, delays it).
**Known limits:** the memory is the node program's, not the PC's (other programs, the supervisor and the interface are
not in it); the numbers are those of the last line, up to 5 seconds old and older still in a node that is stuck (the
screen does not say how old); a node ended or replaced says nothing until the new one speaks; the status line
counts since the node began, not since the last request.
### The seals of the node files (2026-12-06, roadmap R1)
**Scope:** the supervisor (`qwen-ring-supervisor`, library `mesh_peer::supervisor::{seal, copy}`); not the node program
started by hand, which reads whatever file it is given. **Default:** on, nothing to turn on and no switch to turn it
off. **What happens:** beside every node file the supervisor keeps a seal, `node-NN-of-16.bundle.sha256` (one line: the
SHA-256 of the file and its length). A node file counts as **held** (is offered to the other PCs, counts for the ring
that is chosen, is read by the node) only once it is found **sound**: read through, hashed and found to be what its seal
says. A file with no seal is sealed **as it is where the supervisor first sees it** (trust on first use: a file made by
`qwen36-ring-bundle` is sealed the first time it is seen, and the supervisor says so in a line that names the file and
says that nothing before that was checked); a file that is not what its seal says is **renamed `NAME.damaged`**
(not deleted), its seal removed, and it is copied again from a PC that holds it. A file written again more than 2 s
after its seal was made is taken for a new bundle put over an old one and is sealed again (said in a line), because
damage a disk does changes no time. What was found sound is remembered by length and time of change in
`FOLDER/supervisor/verified.json`, so a start of the supervisor does not read the files again. **Copies:** a PC gives
only a file it holds as sound; while it reads the file out it hashes it and says, in the signed end of the answer,
whether what it read out is still what its seal says (a file that went bad since it was found sound says so and is not
held any more); the receiver refuses a file for which it says no, writes the seal with the digest it computed of what
arrived, and only then gives the file its name. The copy messages' magic is now `MSC2`: supervisors of an earlier build
cannot copy from this one or the other way (their beats still match). **About once a day, never while the ring is
asked** (`SCRUB_QUIET_FROM` 20 hours, `SCRUB_EVERY` 24 hours): each file is read again, at 150 MB/s at most, to find
damage that changed no time. From 20 hours after its last reading a file is read again at the first moment the ring is
**not at work for a request**; if the ring has been asked without a break until 24 hours after the last reading, the file
is read then, request or none. What is "at work" is read from the node's own status line (the count of messages its links
sent, every 5 s, see the section above): a node that is loading or waiting for the others, one that has not said its
status yet, one whose count has just risen by 40 messages a second or more (an idle ring sends about one a second to each
of the other nodes, a ring that is asked thousands: [measured](benchmarks/qwen36-idle-send-rate-local.py),
[output](benchmarks/qwen36-idle-send-rate-local.txt)) and one whose count began again, are at work, and so is a PC for 30 s
after the last such sign; a PC with no node is quiet. A request that begins in the middle of a reading holds the reading
(a second at a time) until the ring is quiet again or the day is out; it is noticed within about 5 s, the time between
two status lines, so a request can run beside the reading for that long. The time of each reading is kept in
`verified.json`, so a PC that is switched off at night still reads its files again by its own clock (a file whose time is
missing, as in `verified.json` of an earlier build, or lies in the future, is taken as read now). A PC holds its own pair
of the 16 files (about 11 GB), which is about 75 s of reading a day at 150 MB/s; a PC that holds all 16 (91 GB) about 10
minutes. To have every file read again at once: stop the supervisor, delete `FOLDER/supervisor/verified.json`, start it.
A file that cannot be read or sealed (a read-only or full folder) is not tried again for 10 minutes unless it changes,
and is said once. **Prerequisites:** none beyond the supervisor; a folder the supervisor may write in. **Interactions:** the
supervisor's start says "not held yet" for files still being read; no seal is made for a file that is not whole
(`look`: header and both ends); the bundle program does not know the seals (a new bundle written over an old file is
sealed again by the rule above). **Resources and privacy:** disk: one line of about 85 bytes beside each file and a few
kilobytes of `verified.json`, and every file read once at the first sight, then about once a day at a quiet moment; CPU
of one core while it reads (SHA-256), which beside a ring that is being asked happens only for a file put in the folder
by hand, an arrival of a copy (a copy is hashed as it arrives, not read again), or a file on the last hours of its day
(then it costs the ring that core for about 75 s of reading: **its cost to a ring's speed is not measured**); nothing is
sent on the network beyond the copy's own end. **Measured** ([PERF-355](benchmarks/performance-index.md), [harness](benchmarks/qwen36-file-seals-local.py),
[output](benchmarks/qwen36-file-seals-local.txt), one Windows laptop, the files just written and in the system's cache,
random stand-in): the first check of 16 files, 3.24 GB, took 4.1 to 4.2 s from the supervisor's start to all held (2.2
s in one run on a quieter laptop); a start again with `verified.json` 0.5 s; all read again with `verified.json`
removed 4.1 to 4.2 s (0.78 to 0.79 GB/s, start included; 2.1 s in the quieter run).
**Tested:** 11 unit tests of the seals (the line, first sealing and the restart, a changed file set aside, a file cut
short, damage that changed no time found by reading again, what is remembered trusted only while length and time are
as they were, a file written again sealed again, a file that cannot be sealed not read at every look, a reading that
waits for a quiet moment until the file's last day, one forced on its last day while the ring is at work, one held for
a moment when a request begins in the middle of it, the time of the last reading kept and read back) and 4 of the copy
(arrival sealed and the seal equal to the giver's, a file not what its seal says not given and one that went bad unseen
saying so, the rate, a busy giver); 3 of what tells a ring at work from a quiet one (`node_status::Activity`: a ring
nobody asks is quiet after 30 s, a request seen in the count and forgotten after 30 s, a node that ends); and [23
checks](benchmarks/qwen36-file-seals-local.py) with the real supervisor program on one laptop (every seal equal to a
SHA-256 made by Python, a start again reading nothing, a re-reading, two files damaged by a byte with their time put
back: the second PC refused the one it asked for and held only files equal to the original, the first set that one
aside, and put back by hand it was sealed again, then a ring of the two stood; and three cases of the daily reading
with a ring of two, a file damaged by a byte with its time put back in each: last read 21 hours ago and the ring not
asked, **found 67 s after the ring stood** and not in its first 20 s; 21 hours ago and the ring asked without a pause
for 100 s, **not found during the 100 s (41 whole answers) and found 54 s after the last request**; 3 minutes 20 s
short of 24 hours and the ring asked without a pause, **not found before the day was out and found 22 s after it, with
the ring still being asked and answering every request whole** (84 answers by the day's end, 102 at the end of the
trial, none wrong)).
**Not tried:** two real PCs, a cold disk (how long the first check takes from a disk that is not in the cache, and
for the 91 GB of the real model, is **not measured**: by arithmetic from this laptop's 0.79 GB/s, about 14 s for the
11 GB a PC of 16 holds from the cache, and for the disk's own speed nothing), the cost to a ring's speed of the daily
reading when it is forced beside a ring that has been asked for 24 hours (**not measured**: it is kept to quiet
moments for that reason and forced only so that the check is not skipped for ever), the 40 messages a second that tell a
ring at work from an idle one on a ring of sixteen (idle counts measured on two and four PCs, 1 and 3 a second a node;
sixteen extrapolated, about 15), Linux, a folder on a network share (its times of change). **Known limits:** it keeps out damage by a failing disk, a copy
that went wrong and a program that wrote into a file by mistake, on this PC or on the one a copy came from; it does
**not** keep out a holder of the ring's secret or of write access to the folder who changes a file and its seal
together, nor a file damaged before it was first seen (that one is sealed as it is), nor a file put back by hand
(sealed as it is); damage that changes neither length nor time stays unseen until the next full reading (within 24
hours of the last one on a PC that runs, however busy its ring) or until the file is asked for by copy, and until then it
is held (in the trial one of the two damaged files was found by the copy and the other stayed held, as said); a PC
that was switched off for more than a day finds its files due at its next start and reads them at once, as the first
quiet moment (no node runs yet), which can overlap the node's loading for the 75 s or so the reading takes (not
measured); the reading is not held back at once when a request begins, only within about 5 s (the status line's
period); whether two PCs hold the same
bytes for a place is **not compared** (each PC checks its file against its own seal, a copy against the giver's
seal and the digest of what arrived); the seals are not signed, so they are not a proof against anyone who can write
the folder (a list signed by the ring's builder, [below](#the-signed-list-of-the-node-files-2026-12-06-roadmap-r1), is); the node reads its share when it starts, so a file that went bad after that is read by the node as it was
read.
### The signed list of the node files (2026-12-06, roadmap R1)
**Scope:** `qwen-ring-setup` (`new-ring`, `join`, `sign`, `check`) and the supervisor (`qwen-ring-supervisor --builder-key HEX`; library `mesh_peer::supervisor::{manifest, seal, copy, run, setup}`); not the node program started by hand (it reads whatever file it is given), and not `qwen36-ring-bundle` (it knows nothing of the list: a file it writes after the list was signed is not what the list says, and is set aside until the list is signed again). **Default:** **on in a ring made by `qwen-ring-setup new-ring`** (the configuration carries `builder_key`, which the supervisor takes as `--builder-key`); **off** for a supervisor started with no `--builder-key`, for a ring made with `new-ring --no-builder-key` and for a PC that joined such a ring: the seals alone decide then, as in [the seals](#the-seals-of-the-node-files-2026-12-06-roadmap-r1). **Activation:** `new-ring` on the first PC makes the builder's key; once the 16 node files are built, `qwen-ring-setup sign [--files FOLDER]` on the PC that built them reads them and signs the list; every other PC `join`s with the join file (it carries the public half) and takes the list from the others by itself. By hand: `--builder-key` with 64 hexadecimal digits. **Deactivation:** take `builder_key` out of `ring.json` (or start the supervisor without `--builder-key`): the seals alone decide again; the key and the list stay where they are. **What it is:** the builder's key is an Ed25519 key made by `new-ring` (`builder-key` in the first PC's home, readable by its owner alone where the system has such rights; its public half, 64 hexadecimal digits, is in the join file and each PC's configuration). The list is the text file `node-files.manifest` beside the node files, 20 lines of at most 4,096 bytes: `mesh-moe-files 1`, `made` and the time in seconds, sixteen lines `file NN SHA-256 length`, `builder` and the public key, and the `signature` (128 hexadecimal digits) over every line before it; a list is believed only if the key in it is the ring's and the signature is that key's. **What happens with a key:** with **no list** on a PC no file is held, whatever its seal says (said once; the files are not touched); with a list **that is not the ring's** (another builder, a digest changed after signing, a cut or longer text) the same, and the line says why; with the ring's list a file is held, given and used only if its SHA-256 and length are the list's (its seal is then only a note); a file that is not (read through, or remembered sound by its digest in `verified.json`) is renamed `NAME.damaged`, its seal removed, and copied again; a file the list says and the seal does not is sealed as the list says. **The list spreads like a file** (the copy's place after the sixteenth): a supervisor with none asks every PC it hears, one in 2 s; with one, one PC every 30 s; a list is kept only if it is the ring's and **made later than the one held**, so a newer signed list replaces an older one without a restart. **Copies under a list:** the length of what a PC gives is compared with the list's before any byte is moved, the digest of what arrived before it gets its name (a file that is not the list's is removed and the giver said), so **a PC that holds the ring's secret but is not the builder cannot give a file that is accepted**; a giver whose file is refused is asked for it again after 10, 20, 40 s... up to 10 minutes (the whole file is moved at every try), a connection error after 10 s as before. **Prerequisites:** the supervisor and, to sign, the builder's key on that PC. **Interactions:** the seals, `verified.json`, the daily reading and the copies are those of [the seals](#the-seals-of-the-node-files-2026-12-06-roadmap-r1) (the copy messages' magic stays `MSC2`; a supervisor of an earlier build does not know the list and gives none, though its beats match); `check` says whether a key, a list and the secret half are on this PC; a PC with a key that begins a ring from nothing waits for the list before it copies; files remembered sound (their digest is in `verified.json`) are compared with the list at once and not read again. **Resources and privacy:** a list of about 1.6 KB (by arithmetic from its lines); `sign` reads every file once (SHA-256); the list holds the digests of the model's files, which are not secret; the builder's secret key is **never** in the join file or the configuration, and is not shown; nothing is sent beyond the copy's own answers, which carry the list. **Measured** ([PERF-358](benchmarks/performance-index.md), [harness](benchmarks/qwen36-signed-list-local.py), [output](benchmarks/qwen36-signed-list-local.txt), one Windows laptop, loopback, random stand-in, 16 files of 3.24 GB in the cache): `sign` 1.9 s; all 16 held 4.8 s after it; the second PC took the list 2.1 s after its start and copied its half (1.62 GB) in 39.4 s; a list signed again reached it after 0.5 to 26.2 s (four runs); a file changed with its seal made to match was set aside 4.1 s after the start (all 16 read again). **Tested:** 16 unit tests added to the supervisor's 67 (the list made, read and refused each way, key text and fingerprint; a PC with a key and no list holding nothing; the list's entries against the files; a file set aside by its remembered digest; the copy giving the list whole and saying when it has none, and taking a file only if it is the list's; `sign` needing all 16 files; `check` on the key and the list; the retry's waits) and [46 checks](benchmarks/qwen36-signed-list-local.py) with the real programs: a ring made by the setup program (the secret half not in the join file, the second PC's configuration with the public half only), a supervisor with the key and no list holding nothing and touching nothing, `sign` equal to SHA-256 and lengths made by Python, the second PC taking the list (same bytes) and its half of the files, a newer list replacing it, a file changed with a matching seal set aside and held again once mended, a PC with the key refusing a tampered file that a PC without the key took (the control), the builder's file then taken, a list of another builder and a changed list each refused, and a ring with seals given the key (a file tampered before it was first seen set aside at once). **Not tried:** two real PCs; a cold disk (`sign` of the real 91 GB is about 53 s from the cache by arithmetic, the cold figure unknown); a ring already running given a key later (`new-ring` again on the first PC keeps the secret and makes the key, `join` on the others writes the configuration again and so needs its `--files` and other settings given again: not tried); Linux; a ring of 16 asking for the list every 30 s. **Known limits:** the builder's secret key lies on one PC's disk, **not backed up**: whoever holds it signs any list, and a ring that loses it needs a new `new-ring` (a key is replaced only that way: there is no command to rotate it); it keeps out a PC that gives files that are not the builder's, a disk's damage and a copy gone wrong, **not** a builder who built a bad file, nor a PC without the key (it takes files by seals alone: a ring should have the key on every PC or on none); the first list a PC takes is the first the ring's key signed that it hears, so an **older** list signed by the same key (a rollback by a PC that kept one) is replaced by a newer one but is accepted where there is none; the list does not name the model, only the files (the ring still refuses files of different models); `join` takes the key from the join file, which travels by a way the person trusts.
### Saved conversations sealed on disk (2026-12-06, roadmap R1)
**Scope:** the node's saved conversations (`{"save": name}` / `{"load": name}`, files `NAME.node-NN-of-MM.talk`), whether the node is started by the supervisor or by hand with `--state-dir`; library `mesh_peer::save_cipher` (`Sealer`, `Opener`). **Default:** on, nothing to turn on and no switch to turn it off: a node that writes a save writes it sealed, and reads only a sealed one; **a file saved before 2026-12-06 is refused** (the saves are an optimisation: the text is read again). **What happens:** the file is `MSAVE1`, the length of a chunk, a random salt of 32 bytes, then chunks of 1 MiB each sealed with AES-256-GCM (16 bytes of tag after each). The key of a file is made (HKDF-SHA-256) from the ring's secret, the file's salt and a context, the save's name and this node's place (`name|me/nodes`): a file moved under another name or to another place is refused, and no two files share a key. A changed, cut (also at the end of a chunk), reordered, swapped or extended file is refused, and so is a file opened with another ring's secret. Nothing of the text or of the keys and values is in the file in the clear (the header excepted: the length of a chunk and the salt). Nothing is held whole in memory: a chunk at a time. **Where the files are:** a node started by the supervisor is given `--state-dir FOLDER/supervisor/saves` (unless the configuration's node arguments name one), so saves need nothing set by hand; a node started alone still needs `--state-dir` and the secret it already needs. **Prerequisites:** the ring's secret (the same on every PC). A node started with no secret, which is possible only for a ring on one PC alone, uses the built-in public one: its saves are then sealed with a key anyone can make. **Interactions:** the save is bound to a place and a ring size as before; **changing the ring's secret makes every earlier save unreadable** (the interface reads the conversation again). Saves are **not** taken over between sizes or PCs, and not copied by the supervisor (not built). **Resources and privacy:** disk 44 bytes plus 16 for each MiB of a file; CPU for the sealing (AES-GCM with the PC's hardware instructions where the processor has them); no network. **What it keeps out:** a copy of the files, a backup, a file moved to another PC, a disk read by a program that has not the secret. **What it does not:** whoever holds the ring's secret and the file reads it, and the secret lies **on the same disk** (readable by its owner alone where the system has such rights): it does not keep out a person who has the whole disk or the account (that is the disk encryption's work); the save's name, size and time are not hidden; a person who can write the folder can delete a save or put back an old one of the same name and place (the file is whole and sealed, so it is read): the node then reads an older conversation under that name (a ring refuses files that are not all of one saving, so it would have to be done on every PC; not tried). **Measured** ([PERF-357](benchmarks/performance-index.md), [raw output](benchmarks/save-cipher-cost.txt), one Windows laptop, 256 MiB, five rounds, load not controlled): sealed in memory at 1.0 to 2.6 GiB/s (median 1.5) and opened at 0.7 to 1.5 (median 1.07); read from the system's cache sealed at 0.63 to 0.89 GiB/s against 1.5 to 2.4 plain; the file's write was the disk's (13 to 122 MiB/s) and no cost of sealing could be told from it; for the real 213 MB a node that is, **derived**, about 0.13 s to seal and 0.19 s to open. **Tested:** 6 unit tests (round trips at lengths around the chunk and at every piece size; nothing in the clear and a fresh salt each time; flips, cuts and added bytes refused; chunks swapped or mixed between files refused; a wrong secret, name or place refused; a file on disk) and the check of the interface and the agent's screen against the real supervisor and four real nodes on one laptop ([check_supervisor.py](../apps/ring-chat/check_supervisor.py), with random weights): a save asked on the administration screen made a file on every PC, in the folder the supervisor gave, each beginning `MSAVE1` ([output](benchmarks/qwen36-sealed-saves-supervisor-check.txt), 16 of 16 ok); and [the save and load harness of PERF-274](benchmarks/qwen36-save-faults-sealed.txt) with two real nodes by hand and the stand-in: a conversation saved, loaded and written on gave the same 16 tokens as a run that never saved, a save that one node could not write left the earlier one, and one node's file put back from an earlier save made the whole load refused. **Not tried:** two PCs, the real model (a save of 262,144 tokens is about 213 MB a node by arithmetic; the cipher's rates above are of memory and of a file of a few hundred MB, not of a real ring's save), the slow-disk case of that harness (it needs a program with a test hook), Linux, a save read back after a restart of the supervisor. **Known limit:** the key is of the ring, not of the PC: a PC that has left the ring and kept the secret reads the saves of the others it holds a copy of.
### Setting up a PC: `qwen-ring-setup` and the supervisor's configuration (2026-12-06, roadmap R8)
**Scope:** the example program `qwen-ring-setup` (built with `--features real-model`, beside `qwen-ring-supervisor`; library
`mesh_peer::supervisor::setup`) and the supervisor's `--config FILE`. Nothing of it is on a ring's data path. **Default:**
**nothing is changed on the PC unless it is asked.** `new-ring` and `join FILE` write only files in this user's own folder
(`%LOCALAPPDATA%\mesh-moe` on Windows, `~/.local/share/mesh-moe` elsewhere, or `--home FOLDER`): `ring-secret`, `ring.json`
(the configuration; the one that was there is kept as `ring.json.old` when it differs) and, for `new-ring`,
`join-ring.json` and `builder-key` (the builder's secret key, see [the signed list](#the-signed-list-of-the-node-files-2026-12-06-roadmap-r1);
`sign` writes `node-files.manifest` in the node files' folder); `check` changes nothing; **`install` without `--apply` changes nothing and lists the exact files and
commands**; `uninstall` likewise. **Activation:** on the first PC of a ring `qwen-ring-setup new-ring [--files FOLDER]
[--ask-here] [--no-builder-key]` makes the ring's secret (32 random bytes as 64 hexadecimal digits, readable by its owner alone where the
system has such rights; kept if there is one), **a builder's key** (an Ed25519 key whose secret half stays on this PC, readable by its owner alone where the system has such rights, and whose public half goes into the join file and each PC's configuration as `builder_key`; `--no-builder-key` makes none, and the node files are then held by their seals alone) and the join file; once the 16 node files are built, `qwen-ring-setup sign` on this PC signs the list of them (below); the file is carried to each other PC by a way the person
trusts and read there by `qwen-ring-setup join FILE [--files FOLDER]`; each PC then shows the same **fingerprint** (eight
hexadecimal digits of a hash of the secret) to see that they hold one ring's secret; `qwen-ring-setup check` says what is
wrong; `qwen-ring-setup install --apply` makes the supervisor start by itself. **Deactivation:** `qwen-ring-setup
uninstall --apply`; the files above stay until the folder is deleted. Options: `--files FOLDER` (default `node-files`
beside the configuration), `--peer HOST[:PORT]` (another PC's supervisor where broadcasts do not reach; the first PC's own
address is put in the join file), `--name`, `--ask-here` (this PC is the one people ask from: `--converse 127.0.0.1:7000`),
`--out FILE`, `--replace` (take a join file's secret where the PC holds another; refused without it), `--guest` (`join`: a PC that only asks, [below](#a-pc-that-only-asks-and-asking-from-any-pc-2026-12-09-roadmap-r4)), `--user-steps` / `--admin-steps` (`install`, `uninstall`: only the steps that need no administrator / only those that do, for [the agent's installer](#the-coding-agent-installed-in-one-step-2026-12-09-roadmap-r4r8); neither given: all, as before).
**The configuration** (`ring.json`) holds what a supervisor is started with: `files`, `secret_file` (where the secret is,
**not the secret**), `peers`, `name`, `converse`, `builder_key` (the builder's public key, 64 hexadecimal digits: `--builder-key`), and any of `local_key_file`, `node`, `bind`, `port`, `base_port`,
`copy_limit_mb`, `no_broadcast`, `no_copy`, `no_local_key`, `node_args`. `qwen-ring-supervisor --config FILE` reads it;
**with no `--files` and no `--config` the supervisor reads this user's own configuration if there is one**, so that it
starts with no flags; flags given as well win over the configuration (`--peer`s add to its own); a setting it does not know
or of the wrong kind is refused with its name (a misspelt one is not ignored); `--config` of a file that is not there is
an error.
**What `install --apply` does** (the same as shown by `install`). *Windows* (PowerShell): (1) writes `run-supervisor.ps1`
and registers a task `mesh-moe ring` of Task Scheduler **for this account**, at its logon (no administrator needed),
and starts it: the script runs the supervisor with `--config`, hidden, its words in `logs\supervisor-DATE-TIME.log` and
`.err` (the last eight kept), and **starts it again 10 s after it ends**; (2) **needs an administrator:** three inbound
rules of Windows Firewall, group `mesh-moe`, **by program** (the supervisor over UDP and TCP, the node over UDP), **on the
Private and Domain profiles only and from the local subnet only** (not on a Public network, no rule by port number, no
open address); the group's rules are removed first, so it can be run again. Without an administrator step (2) is left and
said, step (1) done. *Linux:* a user unit `~/.config/systemd/user/mesh-moe-ring.service`, enabled and started with
`systemctl --user`; the firewall is **only described** (ufw lines for a subnet), never run. `uninstall --apply` stops and
removes the task (and the supervisor and node programs it started) and the group's rules, or the unit. **Prerequisites:**
Windows 10/11 with PowerShell 5.1 or later (the task and rules are PowerShell's); a systemd user session on Linux.
**What `check` looks at:** the two programs beside it, the secret (and its fingerprint), the configuration, the disk's free
space for the node files (a pair of the 16 files is about 11 GB), the supervisors' ports (UDP and TCP 47500, UDP 47000 up),
this PC's address, and on Windows the network's kind (a **Public** network is said), the firewall's rules and the task. On
one laptop it took 5.9 to 7.8 s in four runs ([PERF-356](benchmarks/performance-index.md)); run alone, PowerShell's query of the firewall's rules took 3.6 s and that of the task 3.8 s.
**Interactions:** the PC's key for the programs of the PC (`local-key`, [above](#the-pcs-key-on-the-ports-where-programs-ask-2026-12-06))
is not touched and is not the ring's secret; the seals and copies of the supervisor are unchanged. **Resources and
privacy:** a few kilobytes of files; the join file **holds the ring's secret in clear** (on Unix readable by its owner
alone; on Windows it takes the rights of the folder it is made in, which for the default is the user's own, but a USB stick
or a shared folder has others): anyone who has it can join the ring, so it is to be deleted after use; the fingerprint
shows 32 bits of a hash of the secret and nothing a person could use; the supervisor's logs: eight files kept, their size
is **not measured**; the supervisor runs as the user at logon, with no extra right. **Tested:** 13 unit tests (the
fingerprint, the join file read back and a changed one refused, a secret made once and taken without replacing another, the
configuration as flags with no secret in it and a misspelt or mistyped setting refused, the peer's port, the Windows steps
(by program, Private and Domain, local subnet, never Public, rules removed first), `uninstall` taking back what `install`
does, a path with a quote or a space, `apply` skipping an administrator's step without one and a hint, failing with what
the command said, a shell that does not end being stopped, the check naming what is missing and creating nothing, and
**the Windows script run for real** with a stand-in for the supervisor in a folder whose name has a space and a quote: the
supervisor started with the configuration, one log for each start, started again after ten seconds); on one Windows laptop
with the release programs: `new-ring`, `join` into another folder (same secret and fingerprint; a second join with the same
file is "already held"; with another ring's secret refused), `check`, `install` and `uninstall` listing their steps and
changing nothing (no task and no rule after), and the supervisor started with **no flags** from a configuration in a user
folder (`LOCALAPPDATA` pointed at a scratch folder), with `--port` over the configuration's, with an unknown setting, with a
missing file and with nothing to read, each saying so. **For real (2026-12-06, from an ordinary terminal, with the owner's yes, on that laptop):** `new-ring --ask-here`; `install --apply` (the task only: made and started, the supervisor up and listening on UDP and TCP 47500 with the configuration, one log per start); `uninstall --apply` (task and processes gone, none left); `install --apply` again. A first try from a **sandboxed command shell** (an agent's) wrote its files where the scheduled task could not see them: the task's script ended at once (result 0xFFFD0000), and after a script was found the supervisor said its configuration was not there; from an ordinary terminal it works. Because that failure was silent, `install` now waits up to 15 s for the task to be running and the supervisor to be up, and says what it saw if not. **Not tried:** the firewall step of `install --apply` and `uninstall --apply` (an administrator's) on a real
PC, the firewall rules' effect with two PCs (and that a ring
forms through them), the task's start at logon, Linux and WSL2 beyond the unit tests of the text, a PC with a policy that
forbids tasks or rules, a join file carried on a USB stick. **Known limits:** the secret travels in a file by a way a
person trusts; **a pairing by a short code over the network is not built**, nor encryption of the file; a leaked secret is
replaced on every PC (delete `ring-secret` and `new-ring` again, `join` on the others, `--replace`); the supervisor starts
at the user's **logon**, not at boot (a service is not built: a PC switched on with nobody logged in runs no ring); a rule
names the program's path, so rebuilt or moved programs need `install --apply` again; nothing here sets the PC's sleep
(a PC that sleeps ends a ring); discovery by broadcast reaches the local subnet only (`--peer` for others); the node
files are not fetched by this program: the supervisor copies them from the PCs that hold them ([R5](roadmap-qwen-product.md#r5-disk)).
One run of the script test hung once (a `cmd` of the stand-in never ended, its output pipe held for ten minutes) and did not
come back in five more runs; no cause was found.
## Qwen3.6 writing with its own draft head (2026-11-30; experimental)
**On by default** in `qwen-ring-node` whenever the node files or the checkpoint hold the checkpoint's draft head (`mtp.*`; nothing to turn on; [PERF-282](benchmarks/performance-index.md), [PERF-283](benchmarks/performance-index.md)); a conversation (`--converse`) too. **Off:** `--no-draft` (scenarios `"draft": false`), or node files written from a checkpoint without the head; files written before 2026-11-30 do not hold it. Library: `Qwen36Node::add_draft_head` / `add_draft_share`, `set_drafting`, `draft_round`, `next_after_drafts`; `load_qwen36_mtp`; `qwen36-ring-bundle` writes the head when the checkpoint has it. **What it does:** while writing, the head proposes the tokens that follow and the model reads them with the last one in one round, taking back what was wrong: **the same tokens**, more of them a round when the drafts are right. It drafts up to 3 tokens a round and **verifies each only while the head is sure enough of it** ([PERF-293](benchmarks/performance-index.md), built from the real run of [PERF-292](benchmarks/performance-index.md): the share of the softmax the head gives the draft against how often drafts of that certainty were taken, learned as it writes; a refused draft ends the round's drafting, one in 16 is verified anyway, and rounds in which nothing was worth it make the head rest the next ones), never past a stop token; the same on every node. **Off:** `--no-gate` (scenarios `"gate": false`): the number of drafts by how often its recent drafts were right, as before. Costs an exponential a logit of the node's share of the vocabulary at every draft. **Measured on the real ring ([PERF-293](benchmarks/performance-index.md)):** 2.5 to 7.5 percent faster than the earlier rule at 1 Gbit/s with the 4-bit wire. **Known regression (before [PERF-294](benchmarks/performance-index.md)):** on the fast network (8-bit wire) writing with drafts was 7 percent SLOWER than without (49.9 against 53.8 tokens a second) because the cost of a draft was timed at 0.67 of a token and was 0.9 to 1.0. Since PERF-294 the cost is what the rounds show (node 0's reading, given to every node with the first draft's certainty) and a draft is judged by the product of the chances of the drafts before it; NOT yet run on the ring. **Resources** (derived, real widths, 16 nodes, BF16): about 120 MB more weights a node and a tenth more attention cache; the head reads every position (about 1/40 more computing, also on long prompts, in passes of 128 rows). **How a round travels is chosen by the ring at its start** ([PERF-290](benchmarks/performance-index.md); `qwen-ring-node`, on by default; `--no-time-rounds` for a part a row and a built-in draft cost): it times a token alone and rounds of 1, 2 and 3 drafts on its own network and wire, a part a row (the exchanges of one position run while the next computes) against one message of every sum carrying all the rows (and two parts for 4 rows), keeps a part a row unless another way takes a tenth less, puts the sums of a part a row **in flight together** when that takes a twentieth less again, a choice timed at a short context that since [PERF-332](benchmarks/performance-index.md) also holds past a split attention's length ([PERF-291](benchmarks/performance-index.md), [PERF-293](benchmarks/performance-index.md): 7 to 27 percent faster on the ring at 1 Gbit/s with the 4-bit wire, slower on the fast network), and measures what a draft costs, which decides which drafts are worth verifying; every node takes node 0's choice; no token depends on it. `--overlap` / `--no-overlap` (scenarios `"overlap"`) force the sums of a round's rows in flight always or never, for measurements. About 5 to 10 s at the start. On the laptop the timing is noisy (choices differ between starts); on the ring of 16 it chose a part a row for every number of drafts, the layout the earlier ring run had found fastest ([PERF-291](benchmarks/performance-index.md)'s run). For measurements only, scenarios `"time_rounds": true` times again, `"certainty": true` keeps the head's certainty about each draft (its share of the softmax over the vocabulary, one exponential a logit of the node's share at every draft, the same tokens) with whether the model took it, in `"head_certainty"` ([PERF-292](benchmarks/performance-index.md); the gate above uses the same certainty whether or not it is kept), `"time_parts": true` keeps the time of every call of the mixers and of the experts by part of the pass, in `"part_times"` (measurement only; not for the attention split among a group of nodes), and `"time_sums": true` times the sums alone under the scenario's network ([PERF-291](benchmarks/performance-index.md): by rows, where a sum's time goes, two rows of 80 sums in turn against in flight; in the scenario's `"sums"`; a few seconds; `--time-sums` does the same for every scenario and ends). **A message's packets in one system call** ([PERF-288](benchmarks/performance-index.md); `qwen-ring-node`, Windows and Linux): ON; the datagrams of a message to a partner go to the system up to eight a call, the same datagrams on the network. Off: `--no-send-together` (scenarios `"send_together": false`). A system that refuses it gets a call each by itself. The shortest wait before a resend (300 us) can be set for measurements: `--rto-min-us`, scenarios `"rto_min_us"` ([PERF-289](benchmarks/performance-index.md)). Measured on one laptop: sums of messages of several packets about 2 times faster; reading and rounds not measurably faster; more retransmissions. For measurements only: `qwen-ring-node --time-sums` times the sums alone by rows a message before the scenarios, and prints where a sum's time goes in the link ([PERF-286](benchmarks/performance-index.md), [PERF-287](benchmarks/performance-index.md)). Scenarios `"round_parts": N` reads them in at most N parts (1: one message of every sum carries all the rows, same bits; slower on the ring of 16, [PERF-285](benchmarks/performance-index.md)). **Interactions:** saved conversations hold the head's cache (saved with drafting on and off are refused by each other); every node must be started alike. **Tested:** on the tiny checkpoint, drafting writes the tokens of one at a time (rings of 1, 2, 4 and 8, split attention), through saved points, save and load; node files carry the head; four processes on one PC end to end. **Measured:** acceptance on the real weights 88 percent for the first draft (PERF-282); locally on a stand-in with the right drafts given, 1.3 times faster writing (PERF-283). **On the real ring of 16 (PERF-284): it does not pay** — at an emulated 1 Gbit/s writing gains 0 to 10 percent and reading a prompt is about 10 percent slower; turn it off with `--no-draft`. **Quality:** unchanged (the tokens are the model's own); on a ring the 4-byte wire gives the bits of one at a time, and each position's message is its own on the rounding wires. Greedy writing only (no sampling exists). **For measurements** (scenarios of `qwen-ring-node` only, nothing a user sets): `"drafts": 0..3` has every round draft that many instead of the ring's choice (`set_forced_drafts`), the same tokens; results add `by_drafts` (rounds, tokens and median time by the drafts they read) and, on Linux, `prompt_cpu_cores` / `decode_cpu_cores` (processor time of the process over wall time).
**The draft head reads a window of a long prompt (2026-12-02; [PERF-297](benchmarks/performance-index.md); `qwen-ring-node`, library `Qwen36Node::set_draft_window`):** ON by default with a window of 8,192 rows (the context below which the full attention is not split; changed from 2,048 after the ring run of [PERF-298](benchmarks/performance-index.md), NOT measured at 8,192); nothing for a user to set. The head reads only the last 8,192 rows of a long read (a read in chunks of 128 rows or more); the earlier ones are skipped and what the head held before is forgotten, so its keys and values never have a gap. **Off (reads all of it, as before):** `--draft-window 0` (scenarios `"draft_window": 0`); another size: `--draft-window N`. The same on every node (it is part of what the nodes agree on at the start). **Scope/prerequisites:** only with the draft head; no other option changes it. **Interactions:** saved points before the skip can still be gone back to (the head then holds nothing there and reads again what the point had waiting); saved conversations keep their format (the head's positions are numbered from the first it holds). **Effects:** the tokens are the same (drafts are verified); the head's reading of a prompt costs the time of at most 2,048 rows instead of every row (locally 4 times less time on a 6,200-token prompt), its attention over a long context stays short; a node holds up to about 67 MB of rows waiting while a long prompt is read (8,192 rows); the head's first reading of those rows happens when it first drafts (or at the next short read), not during the prompt. **Measured on the ring of 16 ([PERF-298](benchmarks/performance-index.md)), windows of 2,048 and 512:** the head's reading cost (about 10 percent of a long prompt) is gone from the time to the first token, the same tokens, no loss of right drafts on 4,000 tokens of a source file, but on a 16,000-token prompt that repeats a text of 4,000 the drafts fell from 3.97 to 1.81 tokens a round: a window loses the copying of text beyond it. **Not measured:** the window of 8,192, real agent contexts and 262,144 tokens. **Tested:** a conversation with a window of 8 rows writes the same tokens as with all of it through a saved point from before the skip, a save and a load, rings of 1 and 4 nodes, split attention. Measurements: [script](benchmarks/qwen36-draft-window-local.py), [raw](benchmarks/qwen36-draft-window-local.txt).
**The draft head's input matrix in sixteenths (2026-12-02; [PERF-300](benchmarks/performance-index.md); `qwen-ring-node`, library `Qwen36Node::set_split_join`):** ON by default; nothing for a user to set. For the rows the head reads at least 8 at a time (the rows of a long read waiting for it, a first draft after one) each node computes its sixteenth of the head's input matrix (4,096 to 2,048, BF16) and one sum on the exact 4-byte wire puts the parts together; rows read few at a time and a ring of one compute it whole. **Off:** scenarios `"split_join": false` (library `set_split_join(false)`). **Same on every node;** the bits are those of the whole matrix and the head's quality is unchanged. **Effects:** a node holds one more sixteenth of the matrix (about 1 MB); a message of rows x 2,048 x 4 bytes (8 MB for 1,024 rows) crosses the ring for each such read, by halving when the link does that for long messages. **Tested:** rings of 2, 4 and 8 give, to the bit, what computing the matrix whole gives. **Measured:** locally, with no network, the head's cost of reading 2,048 tokens fell 78 percent; **on the ring of 16 at 1 Gbit/s ([PERF-302](benchmarks/performance-index.md)) the head's deferred reading of a prompt fell 44 to 46 percent** (4,000 rows 2.4-2.5 s to 1.3-1.4 s, 8,192 rows 4.9 s to 2.65 s: the head costs a 4,000-token read 5 percent and a 16,000-token one 2 percent, from 10 and 9); a slower network is NOT measured (derived: a loss). **Since 2026-12-03, with a split attention, rows whose keys and values alone the head needs are read by their owners** (below), not this way.
**Rows the draft head only keeps are read by their owners (2026-12-03; [PERF-333](benchmarks/performance-index.md); `qwen-ring-node`, library `Qwen36Node::set_catch_up_by_owners`):** ON by default; nothing for a user to set. **Scope:** a ring with a split attention (node files and checkpoint reading as they are by default) and the draft head, for the rows of a read waiting for the head whose output nobody uses (all but the last at its first draft; all of those read in chunks of 128 while a short read goes by), 8 at a time or more. Each such row is read by the nodes that keep it past the split's length, one in each group: they compute the input matrix for it, pass each other the results, project its keys and values, and below the split's length send those to the rest of the group; past it nothing more is sent, and the head's layer is no longer run whole over those rows (before, past the split's length it was). **Off:** scenarios `"head_by_owners": false` (library `set_catch_up_by_owners(false)`): every node reads every row, through the input matrix's parts summed over the ring. **Same on every node.** **Same bits:** the head's keys and values, its drafts and the tokens. **Effects:** after 8,192 rows (derived) about 11 MB a node sent instead of about 180 MB of a float32 sum; past the split no node needs another's keys and values, and a node computes the input matrix for the same number of values as before. Memory unchanged. **Tested:** rings of 4 and 8, rows below the split's length, straddling it and past it, with all the rows read as they come or a window of 64, two long reads one after the other, and the integer stack with the 8-bit cache on 4 nodes (the tiny head itself stays BF16): the same tokens, drafts and next stream of the head, to the bit; groups of 2, 4 and 8 of 16 gathered right. **Measured locally only** ([harness](benchmarks/qwen36-head-owners-local.py), [raw](benchmarks/qwen36-head-owners-node0.json)): four processes on one laptop, emulated 1 Gbit/s, a stand-in of the real widths, 3,000 rows: the first drafted round after the read 1.5 to 2.1 s instead of 2.8 to 3.2 below the split, and 1.5 to 1.6 s instead of 5.7 to 6.0 past it. **On the ring of 16** ([PERF-335](benchmarks/performance-index.md)) the first drafted round after a read fell from 1.35-1.57 to 0.26 s at 4,000 tokens, from 2.8-3.0 to 0.53 s at 16,000 and from 5.9 to 0.42 s with its rows past the split.
**A pass of many rows through the linear layers by value head (2026-12-02; [PERF-301](benchmarks/performance-index.md); `qwen-ring-node`, library `mesh_engine::qwen36::set_state_by_head`):** ON by default; nothing for a user to set. For a pass of 16 rows or more that is not a round (reading a prompt), on two threads or more, each value head of a node takes a thread of its own for all the rows of a linear layer, instead of every row forking and joining the key heads. **Off:** scenarios `"state_by_head": false` (library `set_state_by_head(false)`, for the whole process); a node with one thread, rounds and fewer than 16 rows go row by row anyway. **Same bits;** no extra memory beyond a copy of one layer's state when a snapshot holds it (once a pass). **Tested:** rings of 1, 2 and 4 on two threads give, to the bit, the streams of one row at a time and the same next tokens. **Measured:** one node alone, best of eight readings, the mixer about 20 percent faster on a loaded laptop; **on the ring of 16 at 1 Gbit/s ([PERF-302](benchmarks/performance-index.md)) the mixer was 8 percent faster and the read NOT faster** (the exchange's waiting grew by what the compute lost): kept on, it costs nothing, and it may count on a faster network (not measured).
**The 4-bit wire's messages rounded in one loop, or a block at a time (2026-12-02; [PERF-304](benchmarks/performance-index.md); measurement switch of `qwen-ring-node`, library `mesh_engine::fine::set_one_pass_rounding`):** the one loop is ON by default (AVX2 and F16C, blocks of 16); nothing for a user to set. **Off (the way before PERF-304, for measuring one against the other in one run):** scenarios `"one_pass_rounding": false` (library `set_one_pass_rounding(false)`, for the whole process); no command-line flag. **Same on every node** (part of what the nodes agree on at the start); **the same bits** either way, in the messages and in the values, so no effect on quality; no extra memory. **Only** the 4-bit wire (`int4-b16`); the 8-bit and 4-byte wires are not touched. **Tested:** `the_rounding_gives_the_same_bits_with_one_pass_off` and `packing_and_rounding_in_one_pass_is_packing_then_unpacking`. **Measured on the ring of 16 within one run ([PERF-306](benchmarks/performance-index.md)):** reading a prompt 1.1 percent faster with the one loop, the sums alone 1 to 4 percent, writing with drafts the same (+0.4 percent on chat).
**The 4-bit wire rounds a vector in place by vector (2026-12-03; [PERF-334](benchmarks/performance-index.md); measurement switch of `qwen-ring-node`, library `mesh_engine::fine::set_vector_rounding`):** ON by default (AVX2 and F16C, whole blocks of 16); nothing for a user to set. It is the rounding a long sum applies to the half of its vector it keeps (reading a prompt; writing's short sums go another way). **Off (as before, for measuring):** scenarios `"vector_rounding": false`; the one-loop switch above turns it off too. **The same bits** either way; no extra memory. **Measured** on one laptop core: a halved sum's own work for 1,024 rows about 20 ms by value and 9 by vector; on the ring of 16 ([PERF-335](benchmarks/performance-index.md)) a 1,024-row sum alone 56.9 to 47.7 ms and a 4,000-token read 8 percent faster. **Tested:** the format's test compares both ways.
**A long pass read by lanes (2026-12-03; [PERF-329](benchmarks/performance-index.md), [PERF-335](benchmarks/performance-index.md); library `Qwen36Node::set_read_lanes`, off unless asked there; `qwen-ring-node`, on by default since PERF-335):** nothing for a user to set. On the ring of 16, after the long sums became faster ([PERF-334](benchmarks/performance-index.md)), a 4,000-token read ran 14 percent faster with the lanes than without (199 against 174 tokens a second; before PERF-334 they gained nothing, PERF-331). A pass of 128 rows or more that reaches no split attention's length is cut in four parts, two a lane, each computing thread taking its parts through every layer, the second a stage behind; the same bits. **Needs:** 2 computing threads or more, parts of long passes (`read_parts` 2 or more, the default of the node program), the same on every node. **Interactions:** beyond the split's length, short passes (drafts' rounds, pieces read beside writers) and several users' rows are read as before. **Measured on one laptop:** one node's read 5 to 11 percent faster. **Off:** `--no-read-lanes` (scenarios `"read_lanes": false`).
**The integer kernel's blocks unpacked signed where many rows meet them (2026-12-03; [PERF-328](benchmarks/performance-index.md); library `mesh_engine::intmat::set_signed`; `qwen-ring-node` scenarios `"signed": false`):** ON by default with a VNNI CPU, nothing to turn on; where 8 rows or more meet a block of a matrix (a prompt read), it is unpacked into signed weights once and met four rows at a time; the same bits; fewer rows read the codes as before. No memory kept. Measured on one laptop: one node's read about 5 percent faster; on the ring of 16 a 4,000-token read 0.7 percent faster (PERF-331: the sums set the pace).
**Turns served together as they come, a long text read in pieces (2026-12-03; [PERF-324](benchmarks/performance-index.md); experimental; `qwen-ring-node --converse`, library `Qwen36Conversations::take_up`, `serve_step`, `read_due`, `set_read_piece`; commands `Command::Turn`, `Command::Step`):** **nothing to turn on**: a request `{"turn": k, "append": [ids], "max_new": N, "stop": [ids]}` is a turn of conversation `k` (held, or a new one) served beside the turns under way, from as many connections as there are turns at once (one turn a connection at a time; a turn of a conversation whose turn is under way waits for it). The text added (if any; else it writes on from its last turn) is **read in pieces of 32 rows while the others write**, then it writes with them; answers `{"conversation": k, "token": id}` a line, then `{"done": true, "conversation": k, "tokens": n, "stopped": b, "first_ms": f, "ms": f, "positions": p}`. **Deactivation:** use the other requests (`append`, `together`), as before. **How it shares:** while a text waits and others write, about half the time goes to each (node 0 says which steps read, and tells every node, one small exchange a step); of several texts the one with the least left is read first; with nobody writing, pieces of at least 256 rows. **For measurements:** `--read-piece N` (rows beside writers; the same on every node, checked at start): longer pieces hold the writers back longer. **Interactions:** the other requests (they work on one conversation at work) now belong to one connection at a time, from its first of them until it closes, and wait until no turn is served; turns that come after a waiting one wait behind it. One turn writing alone writes with the draft head; several write a token each in a pass (lanes); a joining text's draft head reads it once its conversation writes alone. The held conversations count toward `--conversations`. **Same tokens:** a conversation writes what it writes alone: a piece is cut so that every sum goes the way it goes when the text is read at once (on the 4-bit wire short and long messages are summed differently and round differently). **Privacy:** as the conversations: not authenticated (loopback only), and anyone who can send requests can take a turn of any conversation. **Tested:** the tiny checkpoint (1, 2, 4 nodes, split attention past its length, 4-bit wire with the two ways of summing, drafts on and off, three orders of reading; without drafts each saves to the byte what it saves alone); two processes through the protocol ([script](benchmarks/qwen36-turns-local.py)). **Measured locally** (one laptop, two processes, a stand-in, emulated 1 Gbit/s): while a 1,500-token text joined two writers, they wrote at about half their speed and waited at most 0.35 to 0.41 s (read in whole passes: 7 to 13 s), and the text took about twice as long as alone. **Measured on the ring of 16** ([PERF-331](benchmarks/performance-index.md)): a 2,000-token text joining two writers was read at 45 tokens a second, the writers at 31 of 67, their longest wait 0.45 s (read whole: 153, 5, 6 s). **Limits:** a long text can wait while shorter ones keep coming; no reply is stopped from outside once taken up; nothing protects the node from more text than its memory holds beyond the positions a conversation may reach. **Measurement scenarios:** `"join": [ids]` with `"join_after"`, `"join_tokens"`, `"read_piece"` ([script](benchmarks/qwen36-join-local.py)).
**Several users in one scenario (2026-12-02; `qwen-ring-node`, measurement only):** scenarios `"others": [[ids], ...]` (1 to 15 prompts) with the scenario's own prompt as the first user, and optionally `"together_parts": P`: each user reads and writes one token in turn, then all write together until each has `tokens`; the result gives every stream and the tokens a second together and each. The same on every node; no stop; the draft head writes with two or three of them (below), not with more. **Run on the ring of 16:** [PERF-314](benchmarks/performance-index.md).
**Drafts copied from the text already read (2026-12-05; [PERF-343](benchmarks/performance-index.md), [PERF-345](benchmarks/performance-index.md); ON by default since PERF-345, 6 matching and at most 7 copied (`COPY_DRAFTS`), in the library and in `qwen-ring-node`, its conversation too: nothing for a user to set; library `Qwen36Node::set_copy_drafts`; `qwen-ring-node` flag `--no-copy-drafts`, scenarios `"copy_drafts": false` or `[matching, most]`, `matching` 1 to 64, `most` 1 to 15):** while ONE conversation writes, where its last `matching` tokens or more (the one it is about to read included) were seen before in the sequence, at most `most` of the tokens that followed there are the round's drafts and the draft head makes none; of several places the one that agrees on the most tokens (up to 64), the latest of equals; fewer than 3 tokens found where 3 or more may be drafted: the head drafts as usual. After a copied round of which fewer than half the drafts were taken no round copies for 1 round, then 2, 4, 8 and 16 while it goes on missing; a copied round of which half or more are taken ends that (`CopyBrake`; no switch of its own). The model checks copies as any drafts: **the same tokens and state** (tested: rings of 1 to 8, splits, both wires, two conversations taking turns with saved points and saved files; [four processes over UDP](benchmarks/qwen36-copy-default-local.txt), a scenario that says nothing running 6 / 7 and the flag copying nothing). **Deactivate:** `--no-copy-drafts` (the run and its conversation), a scenario's `"copy_drafts": false`, or `set_copy_drafts(None)` (or `most` 0); **other figures:** a scenario's `[matching, most]` or the library call. **The brake off, for measurements only:** a scenario's `"copy_brake": false` (library `Qwen36Node::set_copy_brake`); the same tokens. **Prerequisites:** the draft head, drafting on; set the same on every node; rounds of more than 3 drafts only on a ring of one or where their rows' sums go in flight (a ring of 16 does; `--no-overlap`, scenarios `"overlap": false`, and links that cannot: at most 3), and no more rows than a link takes unacknowledged (its window over a message's datagrams, `Exchange::in_flight`: with Ethernet's datagrams and their window of 64 the 4-bit wire allows the full 15, the exact wire 9; with datagrams of 8,192 bytes and their window of 8 the 4-bit wire 7). **Interactions:** conversations written together (2 or more users in one pass) do not copy; one writer served in turns does, also while a long text joins; `"drafts"` forced for a measurement turns copying off; the head's certainty and its record of right drafts do not count copied rounds. **Resources and privacy:** the ids the conversation read, 4 bytes a position, kept in memory with it (a saved conversation already holds them); a round keeps a copy of the linear layers' states for every row but the last (derived, not measured: about 60 MB a node on a ring of 16 for a round of 15 drafts, 0.5 GB on a ring of 2, 1 GB on one node), and while copying is on (the default) the pool keeps up to 1,000 such buffers instead of 300; nothing leaves the node that did not before. Scenario results add `"copy_drafts"` and `"copied"` (`rounds`, `drafts`, `taken`); `"drafts": K` with `"drafts_from"` now takes K up to 15, to time long rounds of drafts that are right. **Measured on the ring of 16** (emulated 1 Gbit/s, one writer, real weights, 6 matching and at most 7 copied against the head alone, tokens a second; [PERF-344](benchmarks/performance-index.md), [summary](benchmarks/qwen36-copy-ring-summary.txt)): two files rewritten +32% and +28% (73 and 76 to 97 and 98; the first gain is +23% against its steadier head run), an edit asked as a tool call +17% (78 to 91; +12% with the reasoning on, once), a longer file +13%, new text -2 to +1%; the same tokens. At most 15 was better on one nearly verbatim rewrite and worse on the longer file; at most 3 gained less than half. The estimate made before (a simulation on proxy texts, [PERF-343](benchmarks/performance-index.md), [with 6 and 7](benchmarks/writing-review/copybuilt-measured.txt) and with the [ring model's costs](benchmarks/writing-review/copybuilt-model.txt)) was 1.15 to 1.7 times on rewrites, 1.05 to 1.4 on edits, 0.97 to 0.99 on new text; short rules (3 matching, 15 copied) were estimated to write new text slower (0.72 to 0.77, not run on the ring). **The brake on the ring of 16** ([PERF-346](benchmarks/performance-index.md), [summary](benchmarks/qwen36-brake-ring-summary.txt)): where copies keep missing (30 users as JSON, a series of tests) they cost 6 and 9 percent with it and 10 and 20 without; where they are right (a file rewritten, an edit) it never acts. On made-up texts the worst loss replayed is 8 percent with it and 32 without ([PERF-345](benchmarks/performance-index.md), [script](benchmarks/writing-review/copybackoff.py)). **Long contexts, measured there:** a file rewritten after reading 16,000 tokens 67 tokens a second against 42 with the head alone, after 32,000 54 against 39. **Not measured:** contexts past 32,000 positions, a ring of one and rings of other sizes, the quality of what was written. Measurement: `qwen36-node-read CHECKPOINT --long --net 130` (benchmark example: one node's real computing beside a modelled 1 Gbit/s card; needs a checkpoint with a draft head).
**Drafts while two or three users write (2026-12-04; [PERF-340](benchmarks/performance-index.md), [PERF-342](benchmarks/performance-index.md); library `Qwen36Node::set_drafts_together(two, three)`, `Qwen36Node::write_round_together`; `qwen-ring-node` scenarios `"drafts_together": [two, three]`; ON by default, two drafts each for TWO writers and one each for THREE since PERF-342 (`DRAFTS_TOGETHER` = (2, 1), library and node program; (2, 0) before); deactivate: `set_drafts_together(0, 0)` or scenarios `[0, 0]`; no command-line flag):** while two (or three) conversations write together (`write_together`, turns served), each drafts with its own draft head (a step at a time together since [PERF-342](benchmarks/performance-index.md), below), at most `two` (`three`) tokens, as many as its head's certainty allows, and one pass reads for every one its token and its drafts, a row a part; wrong drafts are taken back per conversation. With four writers or more, or [0, 0], a token each as before. **Since PERF-342 the sums of these passes always travel in flight together** (before, only where the ring's timing at start chose it for one user's rounds: where it did not, or with `--no-time-rounds`, drafting for two crossed the network about four sums one after the other for each of one without drafts); `--no-overlap` (scenarios `"overlap": false`) sends them one after the other, for measurements; where the link cannot hold sums in flight, a token each as before. **The same tokens and state** (tested bit for bit against each conversation alone: drafts right and wrong, splits, the 4-bit wire, sums in flight, a long text joining). **Interactions:** needs the draft head and two nodes or more; since [PERF-341](benchmarks/performance-index.md) a drafted pass is computed by lanes too, each lane whole conversations (`set_lanes(false)`, scenarios `"lanes": false`, turns it off; the same tokens and state; on the ring of 16 about 4 percent more tokens with two writers, PERF-342); before its first drafts a conversation's head reads what waits, at most 1,024 rows. **Resources:** a few more copies of the linear layers' states a pass. Scenario results add `"drafts_verified"`, `"drafts_taken"`, `"tokens_a_pass"`. One node's computing of drafted rounds, with and without lanes: `qwen36-node-read CHECKPOINT --drafted K` (benchmark example; needs a checkpoint with a draft head; since PERF-342 its drafted rounds send their sums in flight as the ring's do, so they are not comparable with PERF-341's earlier runs). Set the same on every node. **Measured on the ring of 16** at an emulated 1 Gbit/s, short contexts ([PERF-342](benchmarks/performance-index.md)): 2 users 33.7 to 46.1 tokens a second each, 3 users 30.4 to 34.8 (PERF-340, before lanes: 33.6 to 42.9, and nothing at 3). A text joining two writers was read as fast while they drafted. Quality is untouched (same tokens). **Not measured:** long contexts, writing the head drafts badly.
**The draft heads of several writers a step at a time together (2026-12-05; [PERF-342](benchmarks/performance-index.md); library `Qwen36Node::set_heads_together`; `qwen-ring-node` scenarios `"heads_together": false` to turn off; ON by default, library and node program; no command-line flag):** where two or three writers draft, each step of drafting is one pass of the heads still drafting, a row each: one sum of their attention, one of their experts and one choice of tokens for all, instead of a head after the other. **The same drafts, with the same certainty, and the same tokens and state** (tested bit for bit against the heads one after the other, and by random operations against each conversation alone). **Falls back to one after the other,** by itself: where any writer's head would pass the length from which its attention is split (a conversation whose head holds 8,192 positions or so, as after a long read), or where several rows in one message would be rounded otherwise than one (the 4-bit wire's steps). A head with 8 rows or more waiting reads them first by itself (by their owners where split). **Prerequisites and interactions:** drafts for several writers on (above); the same on every node. **Resources:** none beyond the rows of a step. **Measured on the ring of 16** ([PERF-342](benchmarks/performance-index.md)): 2 to 5 percent more tokens than the heads one after the other, the heads' part of a pass 18 to 31 percent less (on one laptop with a modelled network 35 to 47). Measurement: `qwen36-node-read CHECKPOINT --drafted K --net 130` (benchmark example: one node's real computing beside a modelled 1 Gbit/s card; needs a checkpoint with a draft head).
**Rows of several users in one part since [PERF-316](benchmarks/performance-index.md) (2026-12-03; the same tokens; nothing to set):** a full attention's matrices work on all the part's rows together (rows below the split's length), each conversation reading its own cache, and the integer kernel takes a block of its rows through every input before the next block. Rows grouped in a part remain OFF unless set (above).
**Lanes for several users (2026-12-03; [PERF-320](benchmarks/performance-index.md), [PERF-321](benchmarks/performance-index.md); library `Qwen36Node::set_lanes`; `qwen-ring-node` scenarios `"lanes": false` to turn off):** ON by default (on the ring of 16: 8 users 17 percent faster, 16 users 26, 2 and 4 the same). A pass of several conversations' rows is computed by as many lanes as computing threads, each taking whole parts (users' rows; of a drafted pass whole conversations, [PERF-341](benchmarks/performance-index.md)) through all the layers on its own thread, instead of the threads sharing each part's matrices; the sums are asked of the one thread of the exchanges in the parts' order, so the messages are the same. **The same tokens and state.** Used only where no row reaches a split attention's length (beyond it, the pass runs as before), with two computing threads or more, two parts or more and, for a drafted pass, two conversations or more; a single user's rows follow one another and are not computed by lanes. No more threads than before (the pool's workers rest meanwhile). Locally, one node at a ring node's share: 12 to 26 percent less time a row with 4 to 16 users; no gain on 2 processes holding half the model each. On the ring of 16 the computing of a pass fell by about 37 percent and the waiting for the network grew. Nodes may differ in it (the messages are the same either way).
**What holds a node's computing: measurement switches (2026-12-03; [PERF-318](benchmarks/performance-index.md); `qwen-ring-node` scenarios only; the same tokens; OFF; NOT measured on the ring):** `"packed": true` reads the mixers' 6-bit matrices from codes packed in 6 bits, a quarter fewer bytes (made at the start when any scenario asks: about 70 MB more a node at the real widths; library `Qwen36Node::pack_mixers`, `mesh_engine::intmat::set_packed`, for the whole process; AVX2 or better, the plain loop reads the bytes); `"silent": true` (scenarios of several users) answers every sum with zeros, so that each node computes alone: no tokens are kept; `"pool_spin_us"` (library `mesh_engine::set_pool_spin`) and `"overlap_spin_us"` (`Qwen36Node::set_overlap_spin`), 0 to 100,000 microseconds, set how long the pool's threads (200 unless set) and the thread of the sums in flight (300) turn before they sleep or give the processor away. The same on every node.
**Sums by shares for users' parts (2026-12-03; [PERF-316](benchmarks/performance-index.md), in flight since [PERF-322](benchmarks/performance-index.md); `qwen-ring-node`, measurement only; library `Qwen36Node::set_scatter_together`, `mesh_engine::allreduce::sum_scattered`, `mesh_engine::overlapped::sum_shares_overlapped`):** OFF. With scenarios `"scatter": true` each node adds only its own share of a part's sum and hands it round: at 16 nodes about 0.4 times the bytes of the groups of four for parts of several rows, about half for a row's, in twice the steps. With two parts or more (a row a part, or `"together_parts"`) the sums travel in flight together; one part of two rows or more sums one after the other. **On the ring of 16** ([PERF-323](benchmarks/performance-index.md)) they paid only with 16 users in eight parts (180 against 156 tokens a second together); with 4 and 8 users they gained nothing. The quality check measures it on every sum with a `/shares` variant. On 4 or 16 nodes, with groups of four (`--radix 4`, the default) and a wire that packs its messages (8-bit or 4-bit); otherwise the parts are summed as usual. **It changes the output:** each sum is rounded once more (8-bit), so a conversation may write other tokens beside others than alone (every way by shares writes the same as every other, however the rows are grouped); the quality is NOT measured. The same on every node. Tested in threads and with 4 processes; **on the ring of 16** ([PERF-317](benchmarks/performance-index.md)): it gained only with 16 users in two parts (147 tokens a second together against 128 with a row a part); with 4 and 8 users a row a part was faster. Keep it off until its quality is measured.
**A pass of several rows in parts since [PERF-315](benchmarks/performance-index.md) (2026-12-03; `qwen-ring-node` and the library; the same tokens; measured on the ring of 16 in [PERF-317](benchmarks/performance-index.md): 8 users 15.7 tokens a second each against 12.3 the earlier way, one user as before):** **ON, nothing to set:** (1) at a full attention with no row past the split's length every part asks for its sum as soon as it has attended, instead of every part waiting for all of them (a round of drafts of one user too); undo for measurements: scenarios `"wait_at_full": true`, `Qwen36Node::set_wait_at_full`. (2) While several conversations write together the draft head does not read their rows: each keeps its last 1,024 (8 KB a row) for the head to read when it writes alone (the first rounds then draft from at most those; about 0.3 s once on the ring, derived); with `--draft-window 0` (read everything) it reads them as before; undo: scenarios `"defer_drafting": false`, `Qwen36Node::set_defer_drafting`. **OFF** (on the ring, PERF-317: nothing with several users, perhaps a few percent for one): the two threads of a pass in parts waiting for each other turning for up to 1 ms instead of asleep (scenarios `"hot_handoff": true`, library `mesh_engine::overlapped::set_hot_handoff`, for the whole process): it keeps processors busy while they wait, and on a laptop whose threads share cores it slowed the computing. Every result's `per_pass_ms` now holds `"kept"`, the time after a pass of several users spent on their draft heads. The same settings on every node (the nodes compare the scenarios).
**A pause before a scenario, and what the machine did (2026-12-02; `qwen-ring-node`, measurement only):** scenarios `"idle_s": N` (0 to 300, default 0; no command-line flag): every node waits N seconds before the scenario, then they meet as before it. Every scenario's result holds `"machine"` (always, Linux; zero where the system does not say): seconds since the program and the machine started, the 1-minute load, the transparent-huge-page setting, the process's huge-page memory, and over the writing the process's page faults and processor time, the whole machine's busy and stolen processor time, the kernel's counts of huge pages allocated and collapsed and of compaction stalls. **Effects:** none on the tokens; a few reads of `/proc` and `/sys` per scenario, outside the timed rounds; no data of the conversation. **Why:** to find why the same drafted scenario ran 15 percent slower at the start of some ring runs ([PERF-306](benchmarks/performance-index.md)); **measured ([PERF-307](benchmarks/performance-index.md)):** on the ring the moment of the run makes no difference.
**Each role of the threads on a processor of its own, and where they ran (2026-12-02; `qwen-ring-node`, library `mesh_engine::cores`; measurement only, Linux):** scenarios `"pin": true` (default false: wherever the system puts them; no command-line flag): the node's own thread, its first worker, the threads of the exchanges and the other workers each on one of the processors the process may use (it needs four); `false` gives them all of them again. Every result's `"cores"` says, for each role, how many pieces of work it did while writing, their time, on which processor, and how many ran where the exchanges had last been seen; `"machine"` also gives the network's interrupts and received-packet work by processor. **Same on every node;** the same tokens; recording costs two clock readings and a processor question a piece (not measured apart). **Tested:** `a_pinned_thread_runs_on_its_processor`, `each_role_has_its_processor_where_there_are_four`. **Limitations:** a pinned layout may be worse than the system's on another machine. **Measured on the ring of 16 ([PERF-309](benchmarks/performance-index.md)):** no gain, and it does not prevent some machines computing slower. Why it exists: [PERF-308](benchmarks/performance-index.md).
## Two-PC test kit: computing, a ring of two and the sums, on Windows and WSL (benchmark only, 2026-12-04; experimental)
**Scope:** scripts around the example programs `qwen-ring-node` and `qwen36-node-read` and the stand-in checkpoint ([kit](benchmarks/two-pc-test/README.md)); not a CLI capability and not part of any program. **Default:** nothing; **use:** build the folder with `make_kit.py` and run `trial.cmd` (Windows) or `bash trial.sh` (Linux, WSL) on both PCs; **off:** delete the folder (under WSL also `~/mesh-trial`). **Prerequisites:** two PCs on a wired LAN, UDP 47000 to 47100 open inbound (administrator rights; under WSL also the Hyper-V firewall and `networkingMode=mirrored`, Windows 11 22H2 or later); remove the rules afterwards. **Resources:** about 1 GB of disk a PC, a few minutes of two compute threads. **Privacy and security:** random weights and random token ids only; the results name the processor, the network card and the addresses (keep them private); the ring's transport is a measuring prototype, not for real data (the kit's folders built before 2026-12-05 have the links' earlier encryption, whose keys and nonces repeat; build the folder again for the corrected one, the same on both PCs). **Tested:** as two processes on one laptop ([PERF-337](benchmarks/performance-index.md)). **Limitations:** under a mirrored WSL on that laptop the timed sums of 1,024 rows stop (cause not established); never run on two PCs.
## Qwen3.6 one node's computing and bytes, by the size of the ring (benchmark example, options of 2026-12-05)
**Scope:** `cargo run --release -p mesh-model --example qwen36-share-check -- ...` (a measurement program; not a CLI capability): one node's share at the real widths with random weights, computing alone, the partners of its sums answering at once. **Default:** node 0 of 16, 40 layers, passes of one row, nothing counted. **New options:** `--nodes N` (2, 4, 8 or 16; 1 would need the whole model in memory), `--layers L` (a multiple of 4: three delta-net to one full-attention), `--count` (with `--read`: the sums on the 4-bit wire, grouped and halved as `qwen-ring-node` cuts them, and the steps, messages, datagrams and bytes node 0 would send in a pass, printed; nothing is sent), and `--rows` takes a list (`1,4,64`), the node built once. **Off:** leave them out. **Resources:** memory grows as the nodes get fewer: with 8 layers the share of 2 needs several GB (the harness prints each run's peak on Windows). Nothing is read from or written to disk, nothing goes on the network. **Tested:** used by [`qwen36-node-count-local.py`](benchmarks/qwen36-node-count-local.py) ([PERF-348](benchmarks/performance-index.md)); the counts at 1, 4 and 8 rows agree with the sizes derived from the sums' code (checked by the [estimate](benchmarks/qwen36-ring-size-estimate.py)). **Limitations:** the times are this machine's computing only, not a ring's; the sums' rounding and packing cost is not in them.
## Ring node: a conversation kept open (benchmark example, 2026-11-27)
**Scope:** `nemotron-ring-node` (example, feature `real-model`), with `mesh_engine::nemotron_ring::Conversation` in code; not a CLI capability. **Default:** off (the node runs its scenarios). **On:** `--converse 127.0.0.1:7311` on every node;
**off:** leave it out, or send `{"quit": true}`. Since 2026-12-05 an address that is not loopback is refused, a line that is not a JSON object ends the connection, and the ring's secret and links are as for the Qwen node program ([roadmap R1](roadmap-qwen-product.md#r1-security)). **What it does:** the nodes keep what they read; node 0 takes JSON requests (add text and write, read, save a point, go back to it, start again, quit), see
[the kit](benchmarks/cloud-kit-nemotron-conversation/README.md). **Privacy and security:** requests are NOT authenticated (anyone who can reach the address can use and end the ring); the conversation stays in the nodes'
memory until reset or the end. **Resources:** the attention caches grow with the conversation (about 6 KB a position a node, at most 262,144 positions); a saved point copies the Mamba-2 states (a few MB a node);
waiting, the 16 nodes of a local rehearsal used 5.7 percent of a core each. **Interactions:** the run's `--wire` and `--int`; not with scenarios or drafts. **Tested:** on the tiny model (1, 2, 4 nodes) and on 16 local
processes with stand-in weights. **Measured once on the real model** (16 cloud nodes, their own network, no emulated card): a step of a small agent about 2 s of the ring, 45 tokens a second written, which is lower than
the same ring's scenario runs and not explained ([PERF-246](benchmarks/performance-index.md)). **Not measured:** 1 Gbit/s, long conversations.
### A PC that only asks, and asking from any PC (2026-12-09, roadmap R4)
**Scope:** the supervisor (`qwen-ring-supervisor`; library `mesh_peer::supervisor::{talk, door, run, copy, plan, decide, wire, setup}`), `qwen-ring-setup join --guest`, the chat interface (`ring_chat.py`, `slots.py`, `ring_link.py`) and `/ring`. Not the node program, except that a supervisor starts it with `--conversations 64`. **Implemented; tried with the supervisor's unit tests and the interface's tests on stand-ins; not tried on two real PCs.**
**What it adds.** (1) A PC can **only ask**: it is a *guest*. It holds no node files (none is copied to it), starts no node, takes no place in a ring, and still shows the ring and answers the programs of its own PC. (2) The interface can be on **any PC**, not only on the one that holds the ring's first node: the supervisor of the PC asked passes the conversation lines, **encrypted and authenticated with the ring's secret**, to the supervisor of the first node's PC. (3) A PC **joins or leaves the ring while it runs**, from `/ring` (key `e`) or `POST /ring/admin {"action": "join" | "leave"}`.
**Default:** a PC takes a place as before (`guest` off). **Activation of a guest:** `qwen-ring-setup join FILE --guest` (writes `"guest": true` in the configuration and puts `--converse 127.0.0.1:7000` there, as `--ask-here`), or `qwen-ring-supervisor --guest [--converse ADDR]`; at run time `join` (this PC takes places from now on) and `leave` (it only asks), both kept in the configuration file for the next start if the supervisor was started with one. **Deactivation:** `join`, or take `"guest"` out of `ring.json`. Forwarding needs nothing to turn on: a supervisor whose PC has no first node passes the requests when it has `--converse`, and says `"forwards": true` in its status; the interface then asks as if the node were here. **Prerequisites:** one supervisor build on every PC (the beats' magic is now `MSU4`; **a supervisor of an earlier build, `MSU3`, is not heard by this one, and the other way round**), the same ring secret everywhere, the supervisors' port (UDP and TCP 47500) open between the PCs (a guest needs the inbound rule too, for the beats and for the answers). `join` refuses, with the supervisor's words, where the disk has under 11 GB free (a pair of node files, `setup::PAIR_BYTES`).
**How the forwarding works.** The supervisor's TCP port 47500 took file requests (`MSC2`); a request that begins `MST1` is a conversation. The asking supervisor opens it to the PC that holds the first node (its address from the beats; the plan's number is checked, so a ring that was replaced is refused, not guessed), proves it knows the secret with an HMAC over both sides' random numbers (`Key::new(secret, "talk")`), and both derive one AES-256-GCM key per direction. Each line travels as frames `[u32 length][sealed]` of at most 64 KiB, the nonce a counter (a frame changed, swapped, left out or cut fails to open). The giving supervisor then offers **its own PC's key** to its node 0 and relays; **the asking PC's key is never sent**. At most 256 such conversations are held by one supervisor at a time (`copy::TALKS`), counted apart from the file answers: a conversation does not use one of the places for files.
**Conversation numbers.** The first node holds the conversations of every program of every PC, numbered. A supervisor gives each PC a block of 8 (`beat.talk`, 1 to 131,071; kept in `FOLDER/supervisor/talk`; the first is `talk * 8`): the interface's slot k asks with the block's first + k, so two PCs never share a conversation. Two PCs found with the same block: the one with the larger id takes another, and **what its interface's conversations held is read again** (failures counted as "other numbers on the ring"). A supervisor-started node holds **64** conversations, so **at most 8 PCs' blocks fit**; a ninth PC's request is refused by the node ("no more conversations: close one first") until the ring is formed again. Nothing closes the conversations of a PC that stopped. A first node alone, or a supervisor of before, gives no block: numbers from 0 as before.
**Where node 0 is.** The planner puts node 0 on a PC that has `--converse` when there is one that can take it (the cheapest in copies, as before), else on any PC: the asking is then always through the supervisor. A guest never takes a place; where only guests ask, a ring forms on the PCs that are not guests. A ring needs a PC that is asked from, a guest or not.
**Interactions.** `ring_chat.py --slots 1` keeps one connection to the first node for as long as it runs, and the node gives the requests of one connection alone: **with other PCs asking, use `--slots` 2 or more** (4 is the default). With more slots, the connection of the requests that work on one conversation is now **closed after each request**, and with one slot every new connection puts this PC's first conversation to work first (the node's conversation at work is global). A PC that **leaves** ends its node at once: the others form another ring without it, and the requests under way fail and are read again. The saves (`--save-talks`) are as before, per conversation number. `join` while the ring runs copies files to this PC (about 11 GB) before it takes a place; it asks as before meanwhile.
**Resources and privacy.** What a forwarded line costs: each frame adds 16 bytes of tag and 4 of length; in time, **measured once on loopback only** (+36 ms, +11 %, on a short request of 313 ms; [PERF-390](benchmarks/performance-index.md)), nothing on a network; no speed claim is made. A guest holds none of the node files; its supervisor keeps the same small files as any PC. **What it hides:** the conversation's text and answers from anyone who can see the network between the PCs (the traffic is the ring's secret's own, not the PC's key); a person on the network who does not know the secret cannot ask the node. **What it does not hide:** the sizes and times of the frames; and **every PC that holds the ring's secret can ask the first node for any conversation number**, so the conversations of one PC's programs are not kept from another PC of the ring (the numbering prevents mistakes, it is not a lock). The PC's key still keeps other accounts of the same PC from its ports.
**Tested with the real programs** (2026-12-09, [PERF-390](benchmarks/performance-index.md), [`check_guest.py`](../apps/ring-chat/check_guest.py), [raw](benchmarks/qwen36-guest-supervisor-check.txt)): five supervisors and four real nodes on one laptop over loopback, a random checkpoint: 14 of 14 checks (the guest listed with no files and no place; its status; two requests and their continuations through it; requests at once from it and from the first node's PC with numbers of their own blocks; a PC leaving at its door and a ring of two answering through the guest; `join` refused for the disk). A short request took a median 349 ms through the forwarding against 313 ms from the first node's PC (12 each, one run, loopback: **a lower bound of the software's own share, nothing of a network's**). **Also tested** (2026-12-09, one Windows laptop, no network): the supervisor's unit tests, 92 of them (the talk's handshake and frames, a wrong secret or a stale plan refused, a frame changed, swapped, left out or cut refused, the giver passing a conversation through the file port while a file is taken, a conversation through a second supervisor with the first PC's key, `join` and `leave` answered at the door and reaching no ring, a guest never given a place nor files, a ring formed for a PC that only asks, the planner with node 0 elsewhere, the beats and the list with the new fields, a PC's block kept and chosen again when taken, a configuration kept as a guest and changed); the interface's tests on the stand-in ring (the numbers a supervisor gives, the slots asking with them and the control connection let go after each request, a change of numbers read again by the slots and by the single conversation, `join` and `leave` with a refusal, a first node alone refusing both) and the screen's through pi. **Not tried:** two real PCs; the real model through a forwarded conversation; a firewall in between; the cost of forwarding on a network, or of long answers or several guests; a capture of the wire to see that it is sealed (the unit tests show it); more than 8 PCs; Linux; `leave` with a ring under way on the real node; the extra size of the conversations kept on a node that holds 64.
### The coding agent installed in one step (2026-12-09, roadmap R4/R8)
**Scope:** `apps/ring-chat/agent/` (`build_bundle.py`, `inputs.json`, `install.cmd`, `install.ps1`, `agent.ps1`, `uninstall.ps1`) and `qwen-ring-setup install|uninstall --user-steps|--admin-steps`. A Windows 11 PC only; not for the ring's own nodes. **Implemented; the installer was run in a trial folder of one PC (the user's folders redirected), with the task and the firewall left out; not run on a second PC, nor with the firewall's UAC step, nor with a real ring.** Detail: [ring-chat README](../apps/ring-chat/README.md#installing-the-coding-agent-on-a-pc-in-one-step-agent).
**What it adds.** A folder to carry (`mesh-moe-agent`, about 265 MB) that installs the coding agent on a PC with no network and nothing else installed: the three programs, an embeddable Python with its three packages, Node.js, pi and the interface. The PC becomes a **guest** ([above](#a-pc-that-only-asks-and-asking-from-any-pc-2026-12-09-roadmap-r4)): it asks the ring and shows it in `/ring`; joining the ring is chosen there afterwards (key `e`).
**Default:** nothing is installed unless the person runs it. **Activation:** build with `python apps/ring-chat/agent/build_bundle.py ...` (inputs pinned in `inputs.json`; the builder refuses anything that is not what it pins), carry the folder and the ring's join file (`qwen-ring-setup new-ring`'s: it holds the ring's secret, so it is **not in the bundle**), run `install.cmd [JOINFILE]`. **Deactivation:** `uninstall.ps1` (`-Everything` also removes the secret, configuration, PC key and logs). **Options:** `-NoTask`, `-NoFirewall`, `-NoShortcut`, `-SkipCheck`, `-Replace`, `-DeleteJoinFile`.
**What it changes on the PC.** A folder `%LOCALAPPDATA%\mesh-moe\agent` (programs, Python, Node, pi, sources; **pi's settings and sessions live in it** and survive a re-install, not `uninstall.ps1`); the ring's configuration and secret in `%LOCALAPPDATA%\mesh-moe` (unless already there: then kept); a Task Scheduler task "mesh-moe ring" for this user (the supervisor at logon; the same task as `qwen-ring-setup install`); **after a Windows confirmation (UAC)** three inbound firewall rules for the local network (Private and Domain profiles, by program); "Qwen Agent" in the user's Start menu. The interface (`ring_chat.py`) is started hidden by `agent.ps1` on 127.0.0.1:8080 and left running; its logs (the seven latest kept) are in `%LOCALAPPDATA%\mesh-moe\logs`. **Nothing leaves the PC at install time.**
**Interactions.** `qwen-ring-setup install --apply --user-steps` does the steps that need no administrator and `--admin-steps` the others (without either flag, both, as before; `--home` must be given when the second runs from an administrator's own account). The supervisor's task is the same one other setups register: **installing over a PC whose task points at other programs repoints it**. A guest needs the inbound rules to hear the beats and to receive answers; refusing the UAC leaves a PC that does not see the ring (the installer says so and prints the command).
**Privacy.** The join file's secret is stored by `qwen-ring-setup join` (not the installer) and the file is kept unless `-DeleteJoinFile`; the installer prints a warning when it is kept. The bundle holds the model's tokenizer and template (public files), no key and no ring secret.
**Tested** (2026-12-09, one Windows laptop; the user's folders redirected to a trial folder by `LOCALAPPDATA` and `APPDATA`, so the real task, rules and Start menu were not touched): the three scripts parse with no syntax error; the bundle built (16,311 files, 265 MB); `install.ps1 -NoTask -NoFirewall -NoShortcut -DeleteJoinFile` from a join file: the 16,310 files checked against the manifest, copied, the secret taken as a guest (`"guest": true`, `converse` 127.0.0.1:7000, the first PC's address as a peer), the join file deleted; `qwen-ring-setup install --user-steps` and `--admin-steps` list only their own steps with the installed programs' paths; `agent.ps1 -Check -NoSupervisor` started the interface with the bundled Python (`-I`, its three packages found) in 5 s and `-Stop` ended it; pi 1.7.0 answered `--version` through `run_pi.py` with the bundled Node 22.23.5; a second install over the first (`-SkipCheck`) in 2 s kept pi's settings, made the Start-menu link (target and arguments read back, **not clicked**); `uninstall.ps1 -NoTask -NoFirewall -Everything` removed the folder, the link and the secret, configuration and logs in 18 s. **Not tried:** the firewall step and its UAC prompt, the task registration and removal through the installer (the PC already had that task for another setup, so it was left out on purpose), the Start-menu link opened, pi's screen run from the bundle against a ring, a PC without Node or Python installed, **a PC that is not this one**, Windows 10, a join file on a USB stick, long paths or non-ASCII user names, an antivirus that quarantines `qwen-ring-node.exe` or pi's files. **Limits:** the firewall rules and the elevated step name programs in the user's own folder (whoever can write there can replace a program the rules let through, and UAC shows `powershell.exe`, not the program it runs); the bundle's manifest finds a damaged copy but is itself unsigned; the install is dominated by copying 16,000 small files: **263 s** the first time on this laptop, one run, manifest check included, **no controlled measurement**; building the bundle took over ten minutes on the same disk.
