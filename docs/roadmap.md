# Mesh-MoE implementation status

The plan toward a publishable Qwen3.6 ring (security, any number of PCs, a PC dropping out, the coding agent): [roadmap of the product](roadmap-qwen-product.md).

Updated 2026-10-29. This is a Rust inference research prototype with synthetic and real model components.

The [resident catalog faer/distributive benchmark](benchmarks/distributive-catalog.md)
now runs on16real OLMoE experts. Numerical checks pass, but this group kernel is
25.69..27.47times slower and carries61.9..62.3%more payload. Keep faer as optimized
option, preserve reference defaults and do not integrate this prototype. Full
generation accuracy is not claimed. Owned cleanup recovered after credential
expiry is verified, with no paid retry (ADR0056/0057, PERF-079). Further gains
should target measured bottlenecks and optimized kernels; any revised scalar
strategy needs new evidence before runtime adoption.

The [read-only exact reuse census](benchmarks/reuse-audit.md) has local F32/BF16
positive/negative controls and the16-expert real cloud follow-up below. Storage
equality, same-input operation reuse and scalar distributive groups are counted
separately, with explicit coverage and budgets. No whole-model speedup is claimed.

The Linux static census binary is now validated under WSL on authored files.
An explicit one-node diagnostic plan and cloud-only16-expert conversion are
implemented and offline-tested. The executed follow-up below keeps cloud evidence
separate, with fresh billing/budget reconciliation before launch.

Executed follow-up: [16-expert real OLMoE cloud census](benchmarks/reuse-audit-real.md)
passes structural/integrity/coverage checks; stack/instances/volumes/temporary
role are verified deleted. No within-expert row/32-block duplicates were found.
Scalar grouping suggests43.9982%fewer multiplications in theory; speed/accuracy
are unmeasured. Next matched real-expert faer versus distributive execution before
whole-generation integration. No other block sizes/cross-expert census or new
paid campaign is implied (ADR0055/PERF-078).

Local runtime follow-up: [adaptive catalog execution](benchmarks/runtime-adaptive-catalog.md)
now separates bounded decisions/index plans from decoded weights. Verified reloads
reuse decisions without calibration; checksum, budget, configuration and eviction
tests pass locally. Explicit library opt-in only, default unchanged. Resident
authored repeated-block traces benefit; reload-dominated traces do not show a
consistent improvement. No new hosted CI or cloud campaign for this increment.
Next validate real duplicate rates and complete generation before peer integration.

Earlier selection experiment: the [cached faer/CSE prototype](benchmarks/adaptive-operations.md)
samples repetitions before building a plan, validates/calibrates once and stores
a function pointer per immutable prepared expert. Default chooses faer in7/9
authored cases and CSE in the two larger repeated-block cases; disabled/deadline
controls choose faer. Real duplicate rates and whole-model integration remain
future gates; process-local catalog metadata is now implemented above. Hosted validation
for this local increment has not run; no new cloud campaign was started.

Exact reuse follow-up: [lossless row/expert deduplication and distributive sums](benchmarks/exact-reuse.md)
are now benchmarked separately from quantization on authored weights. Repeated
rows/complete experts can benefit; unique controls regress, and scalar grouped
distributive execution loses against faer despite fewer multiplications. Runtime
defaults stay unchanged. Real-model exact-duplicate auditing remains a future
cloud-only gate, not evidence that existing MoE experts share these patterns.
Milestone status describes executed code/tests, not public-network or real-LLM
readiness. Benchmark evidence and unresolved costs are centralized in
[the performance index](benchmarks/performance-index.md).

Latest profile increment: the [partial expert phase campaign](benchmarks/cloud-expert-profile.md)
captures 12 samples. Faer first-prompt medians are 27.576s generation,
25.412s inclusive cache access and 1.592s expert compute. All outputs exactly
match retained previously oracle-checked native records; a fresh oracle and
fault/recovery checks did not run because the 45-minute lease was too short.
Resources/role are verified deleted. Next bound/configure byte and entry limits,
test larger retained decoded caches, and correct campaign-window admission.

The earlier [real CPU cloud comparison](benchmarks/cloud-cpu-baseline.md)
validates 15 local reference/matrixmultiply/faer samples plus distributed QUIC
recovery against independent handwritten PyTorch: 61predictions and3,068,544logits.
All four fault checks pass and cloud cleanup is verified. Faer improves the
matched one-thread/small-cache baseline; matched residency, persistent caching
and multi-core comparisons remain before drawing scaling conclusions. Earlier
local/TLS/QUIC and unsuccessful cohorts remain in the historical report.

## Ordered delivery plan: useful inference on existing business PCs

Agreed planning direction, 2026-10-28: establish whether existing ordinary PCs
can provide useful private inference without dedicated inference hardware.
Capacity, responsiveness, concurrent use and total operating cost are separate
questions. The three-node cloud result establishes short-run numerical
correctness; it does not establish those business outcomes.

The following order supersedes historical "next" suggestions below. These are
planned gates, not completed features, promised performance or approval for new
paid infrastructure. Keep the original M0-M6 boundaries; the R identifiers below
are work packages for the next delivery sequence.

| Order | Work package / original milestones | Concrete deliverable | Exit evidence required |
| --- | --- | --- | --- |
| R1 — immediate | Transport failures and recovery (M2/M6) | Normalize QUIC connection timeouts at their source; structured fault classification instead of parsing arbitrary error strings; bounded stop/reconnect checks. | Synthetic silent-TCP/UDP, disconnect, malformed/busy and restart tests pass on Windows/Linux without replay or hidden success. Completed-sample reference evidence survives subsequent failures. A later cloud confirmation must separately pass all fault and recovery gates. |
| R2 — immediate | Fair optimized CPU baseline (M1) | Compare native reference and a mature optimized CPU path under matched precision, weights, thread/core allowance, initialization and memory/cache conditions. Retain the existing mixed matrixmultiply results. | Reproducible paired/rotated runs, declared repetition counts and variability, numerical tolerances and JSON/CSV. Separate resident kernels, SSD loading and complete generation. Select a backend by measured whole-workload benefit; document regressions and retain the reference fallback. |
| R3 | Real capacity and longer generation (M3/M4/M6) | Full-checkpoint execution with disjoint expert stores under per-peer budgets; a separate offline oracle; bounded longer contexts/continuations and KV admission. Initial targets are 16/64 generated tokens after implementing and testing the required limits. | Correct outputs for changing routes, measured process RSS as well as payload accounting, unique/replicated bytes and no serving peer retaining hidden full expert weights. Compare with one-node RAM/SSD execution under declared limits; distinguish declared policy constraints from physical infeasibility. |
| R4 | Persistent multi-user headless runtime (M5/M6) | Integrate the full-checkpoint path with shared immutable weights, isolated KV/session state, fair bounded queues, cancellation and incremental token delivery. Exercise 1/2/4/8 simulated users as admitted. | No context leakage, unbounded memory/queues or starvation under declared load; resource ceilings measured/enforced rather than inferred from cache payload. Measure client-observed first-token and decode latency, throughput and queue delay. Record admission refusal, abandoned requests and provider loss. |
| R5 | Private LAN on 2, then 4, then 8 PCs (M2/M4/M5) | Explicitly enrolled universal peers, authenticated LAN discovery/advertisements, observed expert availability and locality-aware placement. Include unequal CPUs/RAM, user activity and controlled departures. | Correctness and bounded failure/recovery on independent PCs; measured NIC/link characteristics, cache/storage/queue/compute costs, per-peer peaks and application responsiveness. Default loopback/public-network restrictions must not be silently removed. Advance only when the preceding size meets its declared objectives. |
| R6 | Second real model: recent smaller Qwen MoE (M6) | Select and pin a suitable Qwen MoE at experiment time; license/architecture review and model-specific adapter/reference, preserving model-agnostic interfaces. Compare on the validated 4/8-peer setup before larger scale. | Independent model-specific correctness plus real total/per-peer memory and storage budgets, routing/attention/KV compatibility and identical-input comparisons. Quantization is a separate accuracy/performance experiment. This is planned Qwen integration, not current support or a promised model size. |
| R7 | Business pilot: 20 PCs, optionally 30 (M4/M5/M6) | Repeat the accepted workload with simultaneous users, heterogeneous contribution limits, replicas and realistic arrivals/departures. Compare capacity-enabled operation and feasible local/SSD/dedicated-hardware alternatives. | Predeclared usability targets met, repeatable resource/failure evidence and a cost report including marginal electricity, awake-PC/network cost and administration. Explicit go/no-go for a useful deployment; record workloads where distribution loses or dedicated hardware is preferable. |
| R8 — after runtime acceptance | Packaging and optional desktop | Installable headless peer/service, safe cache/model lifecycle, explicit contribution controls and stable local API; then a Tauri desktop client. | Reproducible installation/update/removal, opt-in background contribution and enforced resource limits. Runtime remains usable without UI; no desktop work blocks the earlier engineering gates. |

### Measurement and operating rules

- Before each experiment, freeze model/revision/license, hardware/topology,
  precision/backend, thread and memory limits, request mix, cache state, sample
  count and timing boundaries. Measure local single-request latency separately
  from multi-user throughput. Do not estimate p99 from a handful of samples.
- Define the business workload and acceptable first-token time, decode rate,
  concurrency, availability and impact on ordinary PC work **before** the LAN
  acceptance run. These values are unmeasured acceptance targets, not performance
  claims. Include a fixed desktop workload to quantify foreground slowdown.
- Nominal contributed RAM is distributed capacity, not one shared address space.
  Deduct OS/user headroom, dense components, KV/workspaces and replication;
  admission must account for each node and each indivisible expert operation.
- A coordinator is a request/session role on an eligible peer, not a dedicated
  server requirement. Current dense/KV coordination is still a dependency;
  distinguish cancellation after coordinator loss from implemented state migration.
  Public decentralization, contribution verification and complex credit systems
  remain separate later work; preserve the universal-peer design.
- Enrollment, mutual authentication, model integrity, bounded messages/queues,
  revocation and resource accounting apply throughout. A private LAN alone does
  not conceal activations from the peers that execute them. No arbitrary remote
  code or unrestricted filesystem access is part of the model protocol.
- Real checkpoint downloads/execution remain cloud-only under the current test
  authorization. Local verification uses synthetic fixtures. A future physical
  LAN/model rollout requires explicit deployment consent and a fresh resource
  inventory; do not infer permission to install on shared systems from this plan.
  **One exception, recorded 2026-11-05:** the owner approved in chat reading layer 0 of Qwen3-30B-A3B by byte range to the development machine (474.6 MB: the attention, norms and router and the 45 experts that 12 tokens route to) and running it there, for [ADR 0098](adr/0098-a-qwen3-moe-model-what-is-built-and-tested.md) step 3. It is not a general permission: any other real weight on a local machine needs its own approval, and the files stay in ignored local storage.
- Every paid run requires a fresh cumulative budget reconciliation, current
  authentication/quotas/prices, a frozen deadline, independent expiry and verified
  teardown. The existing EUR15 ceiling is not reset by this roadmap. Credit
  balances and estimated billing updates are not a hard spending cap.
- Keep results and unsuccessful trials in [PERF-071 and the performance index](benchmarks/performance-index.md).
  This roadmap sets order and gates; it is not a competing performance ledger.

### Immediate implementation slice

Historical initial slice: start R1 with a synthetic silent-UDP regression reproducing the QUIC timeout
representation. Normalize only the connection deadline boundary, preserve busy
and other transport errors, and require typed failure classification plus a
successful subsequent explicit request. Run existing Rust/offline CI before
considering another cloud confirmation. In parallel at the planning level,
specify the matched R2 CPU comparison; do not infer a native backend speedup
from the differently scoped PyTorch gold-computation timings.

### R2 first executed slice (2026-10-28)

The [resident synthetic full-decoder comparison](benchmarks/cpu-decoder-baseline.md)
now covers dense Q/K/V/O and vocabulary projections plus experts with identical
f32 weights, one thread, rotated timing windows and full-logit/route/greedy
checks. Matrixmultiply remains opt-in: medium regresses, small/large lack a
reliable winner. This does not complete R2. Next evaluate a mature GEMV/batched
path and matched threaded execution, then a cloud-only real-checkpoint baseline
under the same context, budgets/cache state and initialization boundaries.
Keep SSD load and distributed compute as separate comparisons; no cloud
resources or new spending are triggered by this local synthetic increment.

### R2 second executed slice (2026-10-28)

[Bounded local expert pools](benchmarks/cpu-local-parallelism.md) now compare
identical reference arithmetic with direct serial and1/2/4workers. Complete
synthetic top2/top4 generation remains bitwise identical; larger top4 benefits
in this Windows run while small/top2 often regresses. Fixed worker pools are
opt-in and do not enforce process CPU/RSS quotas. Serial dense attention/head
remains on the critical path, and no actual network comparison is added. Next
measure mature GEMV/batched and dense-parallel execution before the matched
real-checkpoint/thread/cache/SSD R2 gate. No paid campaign is triggered here.

### R2 third executed slice (2026-10-28)

[Sequential faer CPU ablation](benchmarks/cpu-faer.md) now tests the same decoder
with mature thin-output matrix/vector dispatch in experts, dense projections,
or both, under a one-thread allowance. Two local synthetic campaigns pass
numerical/route/greedy gates and retain initial outliers and small dense-only
regression. Optional faer-cpu remains off by default;40new packages and compile
cost are documented. This justifies preparing a matched real-checkpoint CPU
comparison, not extrapolating a model-wide/cloud speedup. Cache/storage budgets,
parallel dense/expert interaction and independent oracle remain required R2 gates.
Real weights stay cloud-only with fresh cumulative cost reconciliation before
any provisioning; no paid run is launched by this increment.

### R2 real-checkpoint comparison preparation (2026-10-28)

Cloud developer runner/catalog now expose explicit reference/matrix/faer local
selection over identical verified cached weights. Static CI artifacts include
faer capability; no optimized remote-worker policy is inferred. All original
budgets/guards/reference defaults remain. Synthetic parser/catalog/job checks
were separate from then-pending OLMoE execution. cloud authentication had expired;
fresh cumulative gross cost/quota verification was required before provisioning.
No paid campaign or budget reset is part of this preparation increment.

### R1 confirmation and R2 real-checkpoint slice (2026-10-28)

The subsequent [executed cloud campaign](benchmarks/cloud-cpu-baseline.md) passes
15local reference/matrix/faer samples, four fault checks and distributed QUIC
recovery, with all61predictions independently checked. Dedicated resources and
temporary role are verified deleted. First-prompt median native four-token
times are36.748/31.699/28.815s across three repeats/backend: faer reduces time
21.6% versus reference under one-thread/420MiB-cache conditions. R1's previously
missing cloud failure/recovery gates are confirmed for these explicit cases.
R2 is partial: instrument load/hash/conversion versus compute, assess larger and
persistent decoded caches, then matched multi-core baseline and optimized worker
policy before scaling. Neither the small cache nor the one-thread run establishes
physical model infeasibility on one node. No additional paid run is implied.

### R2 expert profiling preparation

Optional catalog expert phase clocks and local-only
cloud developer `--profile-experts` are implemented/tested with authored tiny
fixtures. Read, SHA256, structure validation, decode and compute counters preserve
failures and verified cache reuse; cache access is their inclusive parent.
See [ADR0050](adr/0050-opt-in-expert-phase-profiling.md) and the optional-feature
index. remote-command service forwarding and route/cache/profile validation are now implemented;
an [authored cache replay benchmark](benchmarks/catalog-cache-profile.md) checks
three payload budgets and retained residency. The later
[partial real-checkpoint profile](benchmarks/cloud-expert-profile.md) now measures
phase shares under one-thread/small-cache conditions. Observer overhead,
persistent real-model requests, cache-budget/entry-limit comparisons and fair
multicore execution remain open. Model weights execute only in the cloud.

## Planned additional model: a recent smaller Qwen MoE

User preference recorded on 2026-10-28: during the future multi-PC campaign,
evaluate a recent Qwen MoE of manageable size alongside the existing OLMoE
baseline. This is a candidate for investigation, not implemented Qwen support,
a selected checkpoint or authorization to launch paid infrastructure.

At experiment time, identify the latest suitable release and verify its actual
architecture, availability and license; pin the exact revision and weight format.
Evaluate total expert/dense-weight storage and per-peer RAM, workspace and KV
budgets, rather than inferring memory needs from active parameter count alone.
Check routing, attention and tensor layouts against the model-agnostic interfaces;
implement any required adapter without hardcoding Qwen into the runtime.

Validate against an independent model-specific reference before comparing local
and distributed execution. Keep quantization accuracy/performance a separate
controlled comparison. Progress through the existing 2/4/8-peer gates before
20-30 peers, measuring correctness, per-token latency, throughput, cold/warm
cache and failures under the same declared budgets. Select the exact model when
the experiment is ready; do not freeze today's release as a future "latest".

**Update 2026-11-05 ([ADR 0098](adr/0098-a-qwen3-moe-model-what-is-built-and-tested.md)):** the model of the first experiment is pinned to
`Qwen/Qwen3-30B-A3B` (revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, Apache-2.0, 48 layers of 128 experts, 8 a token, 61 GB in BF16),
chosen because its attention is the engine's with two numbers changed; the newer hybrid linear-attention Qwen3.5/3.6 MoE models are a later adapter.
Step 1 is done (a head of its own width, the query and key norms per head, a catalog that declares `selected-softmax`); the independent reference,
the cloud loader and the resident binaries without OLMoE written in, and the campaigns follow in the order of the ADR.

## Historical increments and original milestone detail

The entries below retain the evidence and intended follow-ups at the time they
were written. Their historical "next" wording is not the current execution
order; use R1-R8 above and the latest full-checkpoint report for current status.

Earlier increment: [shared three-lane sessions](benchmarks/shared-multi-provider.md)
share one model/decoded local LRU across owner-isolated contexts, with explicit
local/two-provider group dispatch. Six cache-budget windows pass24 fixed-trace
predictions, capacity/auth/replay/lease/cancellation and provider-loss checks.
The large decoded-budget configuration reduces reloads in exploratory host
samples; payload limits are not process RSS limits. The dedicated two-Windows-
guest campaign passes60 predictions across both directions and all three
transports, including loss/restart and zero retained contexts. Near-expiry
connection reuse admits the complete next request budget before sending; the
old-policy regression and unsuccessful guest attempt are retained. ADR0044/
PERF-068 record92 accepted predictions across completed windows, actual checks
and timing boundaries. Next: controlled longer load, dynamic placement, varied
prompts/full-checkpoint loading and staged physical-LAN4/8-node capacity
validation before20-30nodes. Independent hardware remains a separate gate.

Prior increment: [real three-lane groups](benchmarks/real-multi-provider.md)
execute experts of the same token on one local/two remote lanes, with bounded
joined threads and sorted aggregation. Nine real Windows process checks pass
18predictions and loss/restart/admission cases (ADR0043/PERF-067). Matched TLS
ABBA samples show28.3% lower full-check wall for parallel dispatch on one host;
this is not independent-CPU or physical-LAN scaling evidence.

Prior increment: the [three-node cloud pilot](benchmarks/cloud-pilot.md) executes
private Linux non-interruptible instances after interruptible refusals in two AZs. Nine synthetic
shape/transport cases pass 360 main comparisons plus three fault/recovery checks.
After fixing a wrapper that omitted deliberate replay calls, all six real
fixed-trace OLMoE pair checks pass under TLS, persistent TLS and QUIC. Both stacks
were collected/deleted and verified with zero active owned instances/volumes;
the separate staging bucket and temporary role permissions were removed too.
Actual billing/credit application remains unavailable; the gross EUR15 envelope
stays conservative. PERF-061–066 retain failed attempts, source hashes and timings.

Real single-token parallel dispatch across multiple providers and shared-user
session integration now exist in separate development examples. Cache-budget
comparisons retain preparation/compute/remote boundaries. Earlier small-budget
checks had substantial reload cost; network kernel bypass is
not established as the limiting factor. Productize a guarded persistent operator
API client separately from the Rust runtime. Follow with longer multi-user
loads and staged 4/8-node capacity validation before 20–30 nodes. Arbitrary
prompts, full checkpoint capacity and desktop/public-network readiness remain
separate gates; this pilot uses selected weights for a fixed two-step trace.

Prior increment: [private guest shared sessions](benchmarks/private-guest-sessions.md)
passes all three expert transports with disjoint selected-weight storage,
three local control owners, parallel experts, abandonment and explicit worker
restart recovery (ADR0041/PERF-054). Thirty real fixed-trace predictions match the
oracle and all contexts/K/V are released. The two Windows guests share one host;
control clients remain inside the coordinator guest. Next prepare a bounded
3-4-node Linux cloud pilot with explicit budget/deadline/cleanup before provisioning;
20-30-node scaling, independent capacity, arbitrary prompts/longer context and
multi-hour load remain unverified. No cloud resources were created by this gate.

Prior increment: [repeated three-user load](benchmarks/repeated-session-load.md)
adds a separate bounded profile, repeated context resets, mixed client pacing,
anonymous queue/backend observations and resident/private memory sampling
(ADR0040/PERF-053). The workload remains a fixed two-step trace. Next dedicated
guest distribution and independent-machine capacity before an cloud pilot;
longer/diverse contexts and sustained multi-hour loads remain unverified.

Prior increment: [bounded expert groups](benchmarks/parallel-expert-groups.md)
add an explicit grouped provider API and two local/remote lanes to the real shared
session adapter, with ordered aggregation, payload admission and transactional
K/V/error turns (ADR0039/PERF-052). The scalar reference remains default. Next
longer multi-user loads, dedicated-guest distribution and independent-machine
capacity/latency validation before an cloud pilot.

Prior increment: the [shared-session remote expert bridge](benchmarks/shared-remote-experts.md)
connects two authenticated control clients and one shared dense/K/V coordinator
to an existing universal-peer expert process. TLS, persistent TLS and QUIC remain
explicit opt-ins; expert dispatch is sequential. Numerical and worker-loss
evidence is indexed in PERF-051/ADR0038. Next bounded parallel expert groups,
then independent-machine capacity and multi-user admission measurements.
No cloud resources are required for the integration check.

Prior increment: [authenticated control sessions](benchmarks/authenticated-sessions.md)
connects the shared CPU pool to two distinct pinned-TLS identities, with bounded
worker/FIFO admission, sequence/position checks, paused contexts, cancellation
and idle expiry. Real two-step predictions/capacity/trust/cleanup pass; queue/
timeout/malformed cases have controlled unit tests (ADR0037/PERF-050). The endpoint
is loopback-only and model execution is local. Next remote expert integration
under shared control sessions, parallel expert groups and longer/diverse traces;
physical LAN/public deployment remain separate gates.

Prior increment: [bounded shared sessions](benchmarks/shared-sessions.md) adds
a pool borrowing immutable decoder weights, independent K/V and aggregate cache
admission, nonreused pool-local IDs and token-round-robin returned-error turns.
Matched two-user shared/duplicated local trials pass the real oracle; sampled
working set is about2.41/4.80GB, while time variability precludes a causal speedup
claim (ADR0036/PERF-049). This is local library admission; network integration,
idle/ready management, deadlines, parallel expert groups and physical LAN remain.

Prior increment: [bounded full-depth feedback and process bridge](benchmarks/autoregressive-model.md)
adds two native greedy predictions with actual feedback, position-one cached
attention and a complete-prefix independent oracle. A head failure at a nonempty
prefix preserves every layer's position before explicit retry. Layer-qualified
experts bridge to the existing authenticated peer protocol; the local Windows
process harness measures TLS/persistent TLS/QUIC and a two-session TLS workload.
All adapters remain opt-in (ADR0035/PERF-048). General prompt loading, longer
trajectories, fair multi-session admission/shared dense weights, parallel expert
groups and independent-machine capacity/scaling remain open. No cloud or desktop
is needed for the next steps; physical LAN validation remains a separate gate.

Prior increment: [full-depth selected-weight prefill](benchmarks/full-prefill.md)
executes all16actual OLMoE layers, native tokenizer, embeddings and full output
head on a one-token prompt. Every intermediate layer, final logits and first
greedy prediction match the declared reference criteria; head-error rollback and
explicit retry preserve all16positions (ADR0034/PERF-047). The initial stricter
final-logit failure and FP64-head error analysis remain documented. This is one
position, not a feedback loop or arbitrary-prompt/distributed loader. Next more
positions and bounded autoregressive feedback, then real provider distribution
and independent-hardware admission/scaling. No desktop/cloud expansion needed.

Prior increment: [native tokenizer and layout admission](benchmarks/native-tokenizer.md)
adds optional Rust BPE with28encode/56decode parity cases, explicit source/ID/
length policies and no implicit truncation or BOS. The model has50304rows but
only50280registered tokenizer IDs. A metadata-only layout plan checks source
weight counts and separates full-resident and hypothetical SSD budgets; it
allocates/reserves nothing (ADR0033/PERF-046). Next implement bounded loading
and execution of the remaining layers using selected-weight fixtures; full
source staging requires an explicit disk budget and remains distinct from
partitioned storage. Complete generation and physical capacity remain unverified.

Prior increment: [bounded output-head reference](benchmarks/output-head.md)
adds final normalization and full-vocabulary projection, plus final downstream
completion before stack K/V commit. Real50,304-logit outputs match PyTorch
for three tokens in full/tokenwise/mixed/retry modes (ADR0032/PERF-045).
The diagnostic network runs only2of16pretrained layers: these are not complete
model predictions. Next native tokenization and admission/loading of remaining
layers before bounded generation; retain explicit RSS/physical-capacity limits.

Prior increment: [decoded provider cache experiment](benchmarks/decoder-cache.md)
compares streamed loading and2/8/35-entry LRU on identical three-token two-layer
OLMoE traces, with four rotated trials and fresh K/V. All32runs match PyTorch.
Full-fit replay avoids all source loads; small caches get zero hits. This is
bounded decoded-payload evidence, not RSS/capacity or varied-prompt generation
(ADR0031/PERF-044). Next final norm/head and Rust tokenization, then bounded
generation and broader traces/process admission before physical capacity trials.

Prior increment: [transactional multi-layer composition](benchmarks/decoder-stack.md)
adds 1..32-layer stacks, layer-qualified expert dispatch and aggregate cache/
workspace admission. Full/tokenwise/mixed checks use the first two distinct
pretrained OLMoE layers; later-layer returned errors preserve every previous
K/V prefix (ADR0030/PERF-043). This remains supplied-token hidden-state validation,
not whole-model generation. Next final norm/head and Rust tokenization before bounded generation. Independent
hardware capacity and physical LAN scaling remain unverified.

Prior increment: [one complete MoE decoder layer](benchmarks/complete-layer.md)
runs attention, both residuals and top8 FFN on every supplied token, with
full/tokenwise/mixed execution matching PyTorch (ADR0029/PERF-042). Streamed
expert loading is measured separately from FFN execution.

Prior increment: [bounded incremental attention](benchmarks/kv-attention.md)
adds model-bound K/V sessions, transactional appends and reset, with tokenwise
and mixed-chunk OLMoE/PyTorch comparisons and actual cached-path expert inputs
(ADR0028/PERF-041). This is supplied-token attention, not full autoregressive
generation. No cloud is needed
for these component checks; independent hardware capacity remains unverified.

Prior increment: [first-layer natural-text reference](benchmarks/olmoe-natural.md)
passes selected embeddings, RMSNorm, causal RoPE attention and real top8 expert
aggregation against PyTorch, including Rust-computed expert inputs (PERF-040).
Saved natural activations also pass TLS/QUIC in both dedicated guest directions,
with six bounded faults and final cleanup; attention itself is checked locally.
The prior real TLS/QUIC guest baseline remains in PERF-039. Physical LAN capacity,
multi-provider admission and isolated-client XDP remain separate open tasks.

| Milestone | Current status | Required next work |
| --- | --- | --- |
| M0: synthetic CPU MoE | Implemented: seeded FFNs, deterministic routing/top-k/weighted aggregation, CLI, numerical tests and reproducible benchmarks. | Preserve the reference oracle while adding runtime features. |
| M1: optimized CPU evaluation | Reference, blocked and matrixmultiply paths compared on identical workloads; results and backend decisions documented. | Production real-model backend/quantized layouts, kernel/workspace profiling; no universal optimized-backend speedup established. |
| M2: distributed execution | Independent processes, versioned protocol, mutual TLS, bounded requests, failures, replicas, experimental QUIC and loopback DHT. Windows virtual-peer baselines and a three-instance Linux cloud pilot pass; cloud synthetic fanout has 360 main comparisons and three fault/recovery checks. | Two physical PCs on LAN, reverse roles, explicit LAN discovery policy and more remote scheduler lanes. Virtual/cloud results do not establish physical LAN scaling or independent desktop capacity. |
| M3: RAM/SSD storage | Base synthetic cache implemented with concurrent-load protection. Separate opt-in real gated-expert LRU now tested with payload budgets, immutable borrows, failures/evictions and cold/warm traces (ADR0025). | Natural real-model traces, multi-provider admission, mmap/prefetch, physical storage I/O and process-memory admission; payload is not RSS, real cache is single-owner. |
| M4: scheduling | Experimental two-lane cost planning and actual parallel local/remote execution. Online observations, expiry, switching margins, explicit single-expert refresh and missing/oldest-first selection with per-profile attempt/wall admission budgets implemented and measured. | More remote lanes, live queue/admission telemetry, load-change validation and benefit-driven refresh selection, uncertainty/forecast validation and lower-cost planning at high top-k. Existing inference/discovery placement defaults are unchanged. |
| M5: public cooperation | Not implemented as a public cooperative network. Existing peers are explicit opt-in laboratory participants with configured limits/trust. | Verified useful contribution, resource admission, discovery/adversarial deployment, Sybil/free-riding/reputation design. Local computation is not verified contribution. |
| M6: actual MoE model | Partial: full16-layer/two-prediction execution, expert bridge, shared pool/control admission and optional two-lane groups. Six real cloud pair checks and the separate local same-token three-lane example pass (PERF-066/067); ordinary CLI remains synthetic. | Cloud/shared-session integration of multiple remote lanes, cache budgets, longer/varied trajectories, arbitrary-prompt loading and physical LAN/capacity. |
| Desktop | Planned; headless Rust runtime and CLI are independent of UI. | Stable local runtime interface, then native Tauri application and explicit contribution controls. |

## Immediate laboratory and later cloud validation

The user prioritizes the headless runtime/CLI, correctness and reproducible
measurements. Desktop implementation is deferred. Windows11 client peers are
the local guest target; Windows Server is not a product prerequisite. The
[isolated Hyper-V laboratory](benchmarks/hyperv-lab.md) is now installed and
[validated](benchmarks/windows11-two-guests.md):120exact synthetic outputs across
TLS/persistent TLS/QUIC in both directions, six bounded timeout/reset/drop cases,
and final cleanup audit. Guests are shut down for resource conservation. Preserve the existing Kali VM
and shared server/network configuration. Ordinary authenticated TCP/TLS,
persistent TLS and QUIC now pass in this topology; separately evaluate
optional XDP compatibility. Virtual Ethernet is not physical LAN evidence.

Queued2026-10-24 after real-FFN guest baselines: the user authorizes a later
Windows XDP experiment on the dedicated local client VMs. Existing clients are
Hyper-V; do not create duplicates or reuse unrelated hosts or shared guests. First verify
guest virtual-NIC/OS compatibility and a recoverable dedicated-guest checkpoint,
then build a matched ordinary/XDP transport experiment with activation/fallback
evidence. Installing a driver alone cannot establish a gain in the current
Quinn/TCP path. No XDP/host driver change belongs to the current real-weight
correctness campaign. Preserve host networking/SecureBoot and shared resources.

Cloud test preferences recorded2026-10-25, to guide future automation:

- Provider: **cloud**, operated through **the cloud CLI**; scripts may use Bash or Terraform.
- Capacity: **Linux cloud VM interruptible Instances**,20-30simultaneously at target scale.
- Per-node target: **4vCPU and32GiB RAM**, memory-optimized family;
  `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` is the user's reference candidate, subject to current regional
  availability, placement compatibility and pricing verification.
- Topology: private subnets inside a dedicated **private network**, with peers in a
  **Cluster Placement Group**. This is the desired LAN-like cloud experiment,
  not proof of residential/physical desktop LAN behavior.
- Measure aggregate distributed expert-weight capacity. RAM remains owned by
  individual peers; this is not transparent shared-address-space memory.
- Future scripts must handle interruptible interruptions and incomplete capacity,
  declare region/AZ and access method, tag owned resources, enforce a deadline
  and verify cleanup. Region/budget for the future 20–30-node run remain undecided.

These are target-scale preferences, not authorization to start a 20–30-node run.
The explicitly approved three-node pilot is now complete, using non-interruptible after
interruptible refusals, in a US-East cloud region under the conservative EUR15 gross envelope.
Actual billing/credit application is still unavailable. It is distinct from
authorization for any future expansion. Do not silently substitute
another SKU if it changes cost or experimental assumptions; validate the chosen
configuration before provisioning. Record actual compute/storage/traffic costs
and timing in the single performance index when experiments are executed.

The user proposed a later **20–30 cloud-instance experiment for roughly half a
day**, using spot/preemptible capacity where suitable. This is a future test
proposal, not permission to provision paid resources now. About EUR10 was the
user's tentative budget hypothesis, **not a researched quote or a commitment**.
Before provisioning, obtain current region/SKU/OS pricing and a concrete ceiling
covering compute, Windows licenses where applicable, disks/snapshots, public IPs,
traffic and cleanup. Use an enforced experiment deadline and an independent
shutdown/deletion mechanism; budget alerts alone are not a hard spending cap.
Keep an inventory of every created resource and verify removal afterward.

Progress through2,4,8,20 and optionally30 peers rather than starting at full
size. Start with bounded synthetic workloads to establish correctness, queueing,
timeouts, multi-peer capacity, replica recovery and interruptible interruption behavior.
Prerequisites include several remote scheduler lanes (current planner has one
remote lane), bounded concurrency/admission and an explicitly authenticated
private-network discovery policy (current DHT remains loopback-only). A larger
instance count alone does not implement these features.

After the small real-MoE expert/router oracle and full decoding prerequisites
are implemented under M6, load a small licensed MoE checkpoint and validate it
against an independent reference before distributing it. Increase model size
only after correctness and memory/storage limits are demonstrated. Do not claim
that current synthetic FFNs can already load or generate text with an LLM.
Capacity beyond one node and CPU-only operation remain central success criteria.

Record instance type/CPU/RAM/disk, placement/network, model revision/license,
precision, replicas, per-peer working set, actual cost and interruption history.
Compare scaling, cold/warm cache, correctness, latency and throughput with single
node/SSD and static-placement baselines where feasible. Cloud VMs provide
independent allocations but may share physical hosts; their data-center network
and hardware do not represent heterogeneous residential or test-environment desktops.
Retain the LAN campaign as a separate validation step. Actual cloud measurements
and the real fixed-trace integration are now recorded in PERF-062–066, including
the unsuccessful wrapper attempt. Arbitrary-prompt/full-checkpoint and capacity
scaling are still not established.

The current focus is **M6 bounded generation and multi-session admission**, with
M4 parallel dispatch and M2 physical validation remaining separate gates.
Online estimates are bounded, expire, and are updated only after the caller's
verifier accepts execution. Unchosen lanes are not explored automatically;
callers can explicitly refresh one routed expert/lane or recalibrate. Refresh
attempts share a one-second interval per state, even after failure, and their
extra cost is reported separately. An explicit policy tick can prioritize missing
or oldest observations under a fixed attempt/wall admission window, including
failed attempts. This does not preempt kernels, enforce global CPU/RAM quotas,
or solve a twenty-PC scheduler.

The user's LAN experiment should progress through **2, 4, 8, 20 PCs**.
Twenty 20-GB contributions give about 400 GB nominal distributed capacity;
runtime/workspace, attention/KV cache, replication and OS/user headroom reduce
usable weights. No single model size or latency improvement is promised from
that aggregate alone. Follow [the staged plan](architecture/lan-validation.md)
and [two-PC procedure](benchmarks/lan-peer.md). The unified DHT still deliberately
enforces loopback; no firewall or address policy is changed automatically.

Next engineering steps are to validate online observations with changing loads
and real hardware, measure benefit-driven refresh against the oldest-first policy,
integrate availability/admission without bypassing trust/lease checks, and then
extend beyond one remote provider. A real small MoE integration remains a
separate milestone, with the synthetic engine retained for reproducibility.

Priority clarification: [capacity-first validation](architecture/capacity-first-validation.md)
must accompany latency optimization. Demonstrate partial peer storage under
declared limits, compare with single-node SSD offloading, and progress to a
small real MoE. The latest full-store synthetic comparisons do not establish
capacity beyond one node; choosing local whenever it already fits is not the
product's primary success criterion.

Executed capacity follow-up: [128-input disjoint-store trial](benchmarks/partial-capacity.md)
passes on the PC-to-VM route, including bounded caches/evictions and provider
offline/restart. Partial materialization and trace commands are implemented.
The20MiB storage limit is a declared creation budget; full local SSD remains
feasible. Prioritize a small real expert/router oracle and physical resource
admission/LAN validation before claiming actual model capacity beyond one host.

Transport follow-up: [matched TCP/QUIC on the Windows virtual-peer path](benchmarks/routed-transports.md)
passed360 outputs. Successful setup and TCP-connect counters now separate client
connection establishment from repeated application Ping/inference. Startup is
lower for QUIC in this batch; medium/large established-session inference is
slightly slower. Physical LAN, controlled loss/concurrency, per-hop timing and
provider-side execution/queue breakdown remain open; no default transport change.

Network optimization follow-up: [bounded metadata + expert grouping](benchmarks/roundtrips.md)
now verifies1080 exact outputs with rotated baseline/cached/grouped variants on
TCP and QUIC. Medium TCP means175.99/123.38/62.67ms, metadata preparation58.49ms
once per20calls, separately timed. The experimental library path and
`bench-roundtrips` command are implemented; providers require `--expert-batches`.
Defaults, DHT and adaptive scheduler dispatch remain unchanged. Next implement
per-call workspace reuse/fusion measurements, reduced-copy codecs and safe mapped
storage/Candle evaluations independently; real-MoE and physical LAN still pending.

CPU workspace/fusion is now measured (ADR0019/PERF-025): allocations decrease,
latency remains mixed, so opt-in. Single-buffer codec and persistent TCP/TLS
scratch are implemented and CPU-benchmarked (ADR0020/PERF-026); actual routed
codec A/B remains pending. Next safe immutable mmap storage and Candle CPU
evaluation, keeping real-MoE and physical capacity validation explicit priorities.

Windows is the immediate optimization/diagnostic focus. Development-only ETW
benchmark now compares disabled/active providers, formatted sink and synchronous
file logging, with schema/count/loss checks (PERF-027). Active event emission is
lower cost than the tested file logger but slower than formatting to a sink.
Optional coarse runtime ETW phases are now implemented and compared against
actual CLI stderr in PERF-028, including observed regressions. Sampling is per
operation; build/CLI/controller opt-in is required. Continuous tracing remains
off by default. Buffered-logger comparison, finer Windows I/O/queue/codec phases,
mapped immutable weights and real-model/physical-LAN capacity validation remain.

## Current priority after PERF-087: resident distributed capacity

Proceed to the [four-peer resident-capacity pilot](architecture/resident-capacity-pilot.md)
instead of more isolated local tuning. Compare constrained single-node SSD
offloading, four peers whose entire owned expert sets reside in RAM, and an
unconstrained single-node all-RAM control. Equal precision/kernels and zero
expert-load/eviction counters during generation are acceptance gates. The
coordinating peer also owns one expert shard; RAM is placed, not a shared address
space. Real model work stays cloud-only and under the cumulative EUR50 gate.

Next engineering work is optimized policy propagation into the real remote
adapter, bounded whole-shard preload/residency admission and four-way laboratory
dispatch. Current remote F32-reference/420MiB and two-shard paths must not be
compared against local Auto/BF16 as if only transport differed.

First four-node resident real-model result (2026-10-30, PERF-090): the complete
OLMoE model ran from RAM on four 8GiB-limited peers with identical logits and
zero expert loads or evictions during generation, while it does not fit one such
unit. The pilot is single-sample, four predictions, and compares four CPUs of
aggregate quota with one; it is a capacity result, not a speedup claim. The cloud
nodes were deleted after the run.

PERF-091 (2026-10-30) added the matched equal-CPU colocated control and a 32-token
decode with repeated samples: four peers are about 22-24% faster in wall time than
one CPU with identical outputs, the physical network adds no visible cost, QUIC is
about 24% slower than persistent TLS, and 56% of a token is dense work on the
coordinator. PERF-092 and PERF-093 measured dense threading: about 20% of the dense
token pass on a client CPU and 31% of the 32-token wall time on the real resident
pilot (four peers), with identical logits. ADR 0062 makes up to two dense threads the
default, bounded by the CPUs available to the process, with nothing to select; PERF-094
validated it on the real pilot (equal two-CPU allowance: -24.9% wall, plus 7.1% from the
extra CPU alone). ADR 0063 and PERF-095 keep the attention and vocabulary weights as
original BF16 in the resident pilot: -15.7% wall time against widened F32 at an equal two-CPU
allowance, 39% fewer dense bytes, tokens identical and within tolerance of the independent
reference. ADR 0064 and PERF-096 run BF16 experts on up to two threads by default: -18.4% wall time at
an equal two-CPU allowance, -29.5% expert dispatch, identical bits; it needs a second CPU at
every owner. ADR 0065 and PERF-097: handing the dense projections to the persistent helper gains 1.4% on Linux
nodes (more where thread starts are expensive, e.g. Windows PCs, not yet measured); four expert threads
gain a further 5.3% for four CPUs per owner and are not adopted. The dense side stays at 44-47 ms per
token in every setting, about 16.7 GB/s over the 0.74 GB read per token, which points at the
coordinator's memory bandwidth. ADR 0067 and PERF-098: pipelining a layer's expert requests to each owner on its
connection cuts the wall time by 5.2% (two expert threads) to 6.6% (four), with identical bits;
the best setting measured reaches 11.8 tokens/s. ADR 0066 stage 1 and PERF-099: the vocabulary head split over the four peers cuts the
wall time by 6.8% (two expert threads) to 8.2% (four), with identical logits. ADR 0068 and PERF-101 measured the
real weights: the 16-bit values hold 10.52 bits, so a lossless layout can save at most a third of the bytes (a
12-bit split layout: 25%), repeated values cannot be exploited (a per-row dictionary costs 19.3 bits against 16),
and the exponent-packed layout is limited by its decode, not by memory. ADR 0069 and PERF-102: a 12-bit split
layout (high byte indexed, low byte raw, decoded by a byte shuffle) is bit-identical to BF16, 24.8% smaller and, on real
experts on the cloud CPU, 30-34% faster from memory with one, two and four threads. ADR 0069 and PERF-103: on the
real four-peer pilot it is the resident form of the expert, `o`, `v` and head matrices (now the default): identical
logits, 19.4-19.9% less time per token (15.21 tokens/s with four CPUs per peer against 12.26) and 21-23% less memory per
peer. ADR 0070 and PERF-104: the cache and the shard admission now count the real size, so a peer serves its shard from a
decoded-payload budget 22% below its logical size (a third more experts per budget), and the derivation takes 0.95s
instead of 5.2s per 256 experts. ADR 0071: peers advertise the memory they admit for experts, a planner deals the experts out
in proportion to it (257, 329 and 438 of OLMoE's 1,024 on peers admitting 2.34, 3 and 4GiB), and the size of a shard is
estimated from the shape of its matrices; orchestration (probe, plan, start) and unequal shards in the cloud staging
jobs are not built. ADR 0072 and PERF-105: several sessions advance in lockstep, one request per owner and expert with all its rows;
bit-identical to the sessions one at a time (60 of 60 session-runs on the real pilot), 8 sessions make 22.76 tokens per
second against 15.64 for one (+46%, +60% in decode) while each session's token takes 289ms instead of 58ms: a throughput
lever for several users, not a speed-up for one; prefill (a fifth of the wall) and the dense kernel do not amortize yet.
PERF-106: the same pilot on four `4 vCPU / 32 GiB (AMD EPYC 9R14)` (four cores, DDR5) makes 22.54 tokens per second for one session against 15.64
on `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` (+44%, another launch, identical logits): a third of the token time was the node's memory bandwidth, not the code.
PERF-107: on those nodes a token is 22.8ms of expert dispatch, 14.2ms of attention projections read by the coordinator alone at
the node's memory bandwidth (more threads add nothing), 5.8ms of other work and 1.7ms of head. PERF-108 and ADR 0073: owners serve one to four users at once with identical logits; 4 users make 50.4 tokens per second together
(2.3 times one) but each gets 12.6 (0.58 times), the expert dispatch growing 8.7ms per extra user. PERF-109: separate cores for owner and session peer gain 1-3% and eight cores per
node change nothing, the owners use 1.8-2.2 of their four CPUs with four users and spend the same CPU time per token whatever the
number of users: what divides the speed of each user is not cores. PERF-110 and ADR 0074 (rejected): the three kernel helper threads
shared by the connections of an owner were not it either (-0.6% to +1.3% on the mesh). PERF-111: nor is it the users' requests
arriving together (starting the users apart changes the speed by at most 0.2%; they are never in step); the time per expert call fits one
server per owner that all its users share, with a service time of 0.31ms per call (an expert streamed at the node's 31GB/s), busy 24%
of the time with one user and 56% with four. At 1.83GB per token four nodes bound the mesh near 72 tokens per second, so about three
users can each have the speed of one; keeping the speed of each user as users grow needs fewer bytes per expert read, more streaming
capacity per node, or a replica of the mesh for every few users. PERF-112 and ADR 0075 (stage 2 of ADR 0066): the query, key and value rows of a decode step asked from the four owners, with long-lived threads,
make one user 9.3% faster (21.86 to 23.93 tokens per second, five of five pairs, identical logits; 3.9 of the 8ms ceiling because each
of the 16 round trips costs 0.23ms beyond the owner's read); with four users there is no gain. PERF-113 and ADR 0076: long-lived threads for the
expert hand-off (instead of three threads started per layer) make one user 4.6% faster (23.83 to 24.85 tokens per second, six of six pairs, identical
logits): 21.86 to 24.85 since before the rows were asked from the owners. PERF-114: counted layer by layer the expert phase is 87% the busiest owner reading its experts
(0.115ms per call plus 0.31ms per expert; the busiest owner of a layer holds 3.4 of the 8 chosen experts, never fewer than 2), the hand-off and the join
0.4ms per token; this corrects the 7.7ms of unexplained wait suggested by PERF-113. Next for one user: the experts of a layer spread evenly over the
owners (ADR 0078, accepted after PERF-116: each expert on two owners, measured 24.34 to 29.38 tokens per second for one user, +18.2% paired and 6.4ms per token of the
7.2 simulated, +5.8% to +16.2% at a share of the experts, at twice the expert RAM per node, the logits unchanged, an owner holding 4.85GB instead of 2.4GB; two users +12.9% each,
four +9.6%; the owners' side is still a laboratory flag and the placement of the second copies by memory budget is the next step; PERF-117: the spectrum of the real weights closes low rank, Toeplitz and circulant for the weights alone (an expert matrix needs a rank that reads 89-94% of its bytes for 90% of its energy, and its Toeplitz share is that of random entries), leaving the input-covariance form; PERF-118: scored end to end on real text, leaving out the neurons that hold the smallest 1% of an expert's activation energy (46% of them) costs nothing measurable in the next word (+0.16% of perplexity ± 0.4%; 5%: +5.6%; the input side is worse) but the top choice changes in 8.5% of the positions and skipping the down columns alone is worth at most 1.8ms of 34ms, so the question was whether the active neurons can be predicted by a summary much smaller than the gate: PERF-119 and ADR 0081 say not by linear summaries (at 55% of the neurons kept the oracle's expert output is 9.4% off, the true gate 24%, a weighted low-rank gate and up 31%; the inputs are not low-dimensional and the weighted low rank still needs 75% of an expert matrix for an output 22-29% off), leaving a learned predictor, hashing and lower precision untried; PERF-120: but a copy of gate and up quantized to 3 bits, used only to choose the neurons while the computation stays in BF16, meets the criterion fixed beforehand (55% of the neurons kept: expert output 12.1% off against 9.3% for the oracle, 69.6% of the expert's bytes read; a fixed profile and a product over the largest input entries fail), so the next test is end to end (kernel, tokens per second, next-word cost) and PERF-121 ran it: at 55% of the neurons kept the next word is not measurably worse (+0.5-0.6% perplexity, 3,584 positions) but one user is 16% slower (0.84 of the exact speed; 0.90 at 40% kept, +3.6% perplexity), a selected expert call taking 406-450 microseconds against about 310 dense, so the idea is closed on speed; PERF-122: the number of owners became a parameter and a ring of eight was run: with every expert on two owners (256 experts a node) one user runs at 33.6 tokens per second, 1.36 times four owners at the same memory per node and 1.14 times the best of four (which keep twice the experts a node), with the logits of four owners to the bit, so more peers make one user faster at the same total memory; PERF-123: sixteen owners with every expert on two (128 experts a node) run one user at 35.9 tokens per second, 1.08 times the ring of eight at half its experts a node and 1.23 times the best of four, with the logits of four and eight owners to the bit (one copy, 64 experts a node: 32.2), but the query, key and value rows got longer with sixteen owners (PERF-124 asked them from 8 of the 16: +2.6%, 37.6 tokens per second, the logits to the bit; PERF-125 asked the attention output projection from the owners and closed it (a message to the owners costs 0.2 ms a layer, 1.8% slower); PERF-126 timed the phases of a step on the session peer (a decode step is 23.5 ms and 4.2 ms of it, the router, the scores against the cache, the rotary embedding and the weighted sum of the experts, are scalar code that can be computed side by side without changing a bit; the prompt is 14% of the speed the benchmarks report); PERF-127 computed those paths side by side without changing a bit: 11.9% faster, a decode step of 21.2 ms (47 tokens per second without the prompt, 41.8 with it), and 2.3 ms of the step left on the session peer's own computation; PERF-128 asked the owners for the prompt's query, key and value rows: exact and 1.6% faster, below the margin fixed beforehand, so an option (each extra token costs about 0.22 ms a layer for its rows); PERF-129 timed the owners and asked all 16 for the prompt's rows: slower than 8 (0.986), and an owner's computation is only 18% of an ask of the rows (the rest is sending, waiting and joining); PERF-130 measured the floor of an ask (59.7 us a round trip, 6.4 us to wake a thread, 2 us from polling, 5.4 us for an extra token on the wire) and found that about 114 us of the 311 us of an ask of the rows are the product's own stack; PERF-131 timed the codec on the laptop (1 to 2 ns a float: not the cause) and found that eight threads allocating together take 65 to 81 us a call on musl against 6 to 10 on glibc, the libc of our node binaries being musl; PERF-132 built the same commit for glibc: 11.6% faster (a step of 19.4 ms against 21.4) but not bit-identical, because glibc's sine and cosine differ from musl's in the last bit (the `libm` crate's `sincosf` gives musl's bits); PERF-133 put the rotation on that function: the glibc build gives the logits of the earlier campaigns bit for bit (six runs of six) and is now the build for the nodes; PERF-134 confirmed its speed on sixteen nodes (1.125 over musl, nine runs of nine exact) and the job now runs the glibc set by default; ADR 0095 makes what is fast and exact the default in the runtime too (the attention rows from eight owners in a ring of sixteen, the prompt rows from the owners, four expert threads; PERF-135 ran the combination on sixteen nodes: exact and 3.0% faster than the explicit values); PERF-136 and PERF-137 tested the several-users ideas on the nodes (a second token costs a quarter of a call, a group of four tokens a decode is slower, and calls for the same expert hardly ever meet: on sixteen nodes each user keeps 0.81, 0.62 and 0.42 of one user's speed with two, four and eight users, all runs exact, and the owners' queue is not what costs it; no mode of the gate becomes the default); PERF-138 read where a user's time goes from the files of PERF-137 (the owners answer later, 56% of the added time in the expert asks and 30% in the attention rows; the nodes that hold rows and host a user answer 47% later and are twice as busy); PERF-139 separated the causes (with the users on nodes that hold no rows, or the rows on sixteen owners, each user makes about 10% more at eight users and a single user loses about 4%; the gate costs nothing; a token costs an owner the same CPU at eight users as at one); next: the design that relieves a peer with sessions of the rows (proposed in ADR 0096) and the other levers for the load every owner has (fewer bytes an ask, the same matrix of several users answered in one pass, the copy of an expert chosen by load), then low-bit weights (PERF-140: a whole expert at 3 bits takes 0.136 ms a call against 0.280 for the 12-bit layout on the nodes' cores, 2.03 times faster, bit-identical for any thread count; PERF-141: on the real OLMoE weights the plain quantizer costs +6.6% of perplexity at 4 bits, +25% at 3 and a factor 2.07 at 2, so none keeps the model, while one user runs 1.285, 1.296 and 1.326 times faster; PERF-142: with the down matrix at 5 bits and gate and up at 4 (5.04 bits a weight) the experts keep the model (+0.0003 nats, 2.4 times fewer bytes than the split layout) and one user runs 1.278 times faster, the squared-error fit is worse than the plain one and the loss sits in the down matrix; PERF-143: the expert at 4/5 bits takes 0.102 ms from memory (2.68 times faster than split12), one wake of the helpers saves 10%, two rows at a time help from the cache and hurt from memory, PERF-144: with the two rows a range apart the two-row kernels are also faster from memory (the expert at 4/5 bits 0.086 ms, 3.2 times faster than split12) and `rows2` with one wake became the default, which PERF-145 reverted (on the ring of sixteen the `4/5:sq` copy with `one-row` and two wakes makes each user 1.18 to 1.37 times faster than the exact experts for 1 to 8 users, and `rows2` with one wake is 45% to 50% slower than that for two to eight), and PERF-146 separated them on four nodes (the spinning wait of the helpers is what hurts; helpers that give their core up make one wake as fast as two, the two-row kernel adds under 1% to a token, no plan beats `one-row` with two wakes, so the kernel and wake work closes), and PERF-147 made the copy the only form of a low-bit expert (an owner holds 2.17 GiB instead of 4.70 with the same logits and speed; the download and the disk are unchanged), and PERF-148 shipped the copy to the owners instead of the BF16 weights (the archive of a node 0.41 of the BF16 one, the preparation and delivery 3 minutes shorter, the owner ready in 6.6 s, the same logits; one user 2.2% slower than in the earlier launch, to be measured again), so next the profile of a token with the copy, the conversion from the source expert by expert and the Qwen adapter, then a Qwen model of about 30 billion parameters in BF16 and in 3 to 3.5 bits for what it loses and gains), every expert on two owners by default where the node has the memory, fewer messages per layer for the same tokens (measured with glibc as the base), the placement of the copies by the memory each peer has for any number of owners, several users on the ring, the departure of an owner); PERF-115: the activation census found about half of an expert's neurons carrying 1% of the activation's energy, but the output of the expert moves by the square root of the energy left out, so leaving out 0.1% of it would not read about 8.5% and 10% of an expert's bytes at an output 3-4% off; an approximation, not adopted, whose next test is end to end), admitting new sessions while a batch runs, the
foreground slowdown and contribution limits (R5, R8), cloud failure recovery, and only then a larger
licensed MoE.
