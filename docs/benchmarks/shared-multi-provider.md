# Shared sessions with two pinned providers

Development-only extension to `session-service`, using the same bounded control
actor and K/V pool as the one-provider experiment. Ordinary CLI remains synthetic.
One CPU model and decoded local-expert LRU are shared by admitted owners; tokens,
positions and K/V belong to each owner. The backend dispatches one token request
at a time. Its selected experts may run on three lanes, each internally serial;
this is not concurrent whole-model execution for all users or kernel preemption.

## Activation

Build the `mesh-peer` binary and both examples with `model-generation`:

```sh
cargo build -p mesh-peer --bin mesh-peer --example session-service --example multi-model-peer --features model-generation --release --locked
```

Existing local/single-worker invocations are unchanged. The new explicit tail is:

```text
session-service serve|serve-load ROOT IDENTITY TRUST_A TRUST_B TRUST_C CONTROL STOP --multi CATALOG CONFIG_JSON CACHE_MIB serial|parallel [--private-lab]
multi-model-peer serve CATALOG IDENTITY TRUST_CERT EXPERT_ADDRESS tls|persistent|quic 0|2 [CACHE_MIB] [--private-lab]
```

CONFIG_JSON is the bounded `mesh-multi-provider-v1` configuration in the
[three-lane guide](real-multi-provider.md). Exactly two distinct pinned identities,
addresses and shards (0/2 modulo four) with matching advertisements are required.
Odd expert IDs execute locally. Local execution remains on the control backend
thread, with at most two joined scoped remote helpers per group. Serial uses the
same placement; aggregation keeps sorted router order in both modes.

Control remains authenticated **loopback-only**, including with `--private-lab`.
Only expert endpoints can opt into explicit RFC1918 IPv4. No public listener,
discovery, DHT or client-only cooperative mode is added. Activations are visible
to authenticated providers; pinned TLS/QUIC does not hide them from those peers.

Local and worker decoded-cache budgets must each be 24..2016 MiB. The worker's
optional positional budget defaults to 420 MiB. Local cache keeps floor(MiB/24)
entries (840 MiB/35 entries remains the existing default); catalog workers retain
the existing 64-entry ceiling. These are **decoded payload** bounds, excluding
dense tensors, source/decode scratch, activations, K/V, allocator overhead and RSS.
Worker cache metrics are not exported by this harness. A larger budget can reduce
misses but is not a safe whole-process memory limit.

`serve` admits two owners under 1 MiB K/V; `serve-load` admits three under 2 MiB.
Queue/socket/lease/deadline/replay limits remain those of the existing service.
Persistent transports retire a connection before a new request when its
remaining60s lifetime cannot admit the complete request budget; no application
bytes are replayed. Uncapped retired QUIC connections release the sequential
server slot before a new handshake. Transport counters distinguish connections,
reused requests, failures and setup; handshake timing nests inside RPC walls.
A failed token request cancels that owner's context; helpers finish before an
error returns. There is no automatic partial-context resume. Successful cancel,
idle expiry, shutdown and failure must leave zero retained contexts/K/V.

## Local reproduction

PowerShell 7, existing independently verified fixed-trace generation and catalog
fixtures, and release binaries are required. No downloads or cloud API calls:

```powershell
./benchmarks/session-service.ps1 -Source SOURCE -Catalog CATALOG -Output .local-lab/NEW_RUN -TwoProviders -ParallelExperts -ExpertTransport persistent -LocalCacheMiB 336 -WorkerCacheMiB 168
```

`-TwoProviders` defaults off. Without `-ParallelExperts`, the three lanes execute
serially. Transport defaults `tls`; `persistent` and `quic` are opt-in. Explicit
cache overrides require `-TwoProviders`; either provider option requires Catalog.
Output must be a new directory under ignored `.local-lab`. The supervisor owns
its process handles, samples their combined working set at ~100 ms, records raw
private logs/identities and stops only those children on failure or completion.
Omitting flags/restoring defaults disables the experiment; files remain private.

Each window tests two simultaneous control owners, four accepted predictions,
capacity refusal, wrong-position/replay rejection, cancellation, untrusted TLS,
idle expiry and two failed contexts after provider loss. Every accepted token's
hidden output, full 50,304 logits and greedy ID are compared against the existing
independent oracle. This repeats only the known two-token trace, not arbitrary
prompts, a complete checkpoint or a model larger than host memory.

All owners repeat the same prompt: lifecycle/position isolation and reference
consistency are exercised; varied-content isolation remains separate coverage.
The cache sweep changes local and both worker budgets together: 336/168,
840/420 and 2016/1008 MiB, two windows per profile. Therefore it identifies a
configuration effect, not an isolated local-cache speedup. Processes start with
empty decoded LRUs, but OS file caches are **not** flushed. Per-step preparation
combines source access, integrity hashing and BF16-to-F32 decoding; those costs
are not independently isolated. CPU compute covers local FFNs only; remote RPC
and group walls include overlapping work and must not be summed as critical path.

### Executed exploratory host results

Persistent TLS, two samples per configuration, four accepted tokens per window:

|Local / each-worker decoded MiB|Window walls (s)|Mean local prepare (s)|Mean local FFN compute (s)|Sampled combined peak MiB|
|---|---|---|---|---|
|336 / 168|12.9963, 14.3278|9.1330|2.0009|2199.3, 2199.9|
|840 / 420|14.0100, 13.9510|9.3442|2.0046|3184.5, 3186.0|
|2016 / 1008|8.7088, 8.4957|4.0412|2.1652|5548.4, 5552.7|

Windows 11 build26300, i7-1355U,34,029,125,632bytes host RAM, Rust 1.98.1.
Preparation/compute sum successful token events only and are nested in group/
window walls. Whole-campaign local hits/misses (including failure work) are4/286
for both smaller profiles and165/125 for the largest. Every one of 24 accepted
predictions matches; admission/auth/replay/lease/cancel/failure checks pass and
all contexts/K/V are released. Larger cache traded higher RSS for fewer reloads
in this trace. Medium did not beat small. Two uncontrolled samples per profile
are not sufficient to select production defaults or attribute gains to one tier.
These exploratory samples precede the final CLI-validation/cleanup refinements;
per-sample binary hashes were not captured. They remain identified separately
from source-pinned guest results and final regressions.

## Dedicated guest campaign

An elevated Windows PowerShell host can explicitly invoke:

```powershell
./benchmarks/test-multi-session-hyperv.ps1 -ManifestPath MANIFEST -Source SOURCE -Catalog CATALOG -Output NEW_OWNED_OUTPUT -ReuseDeploymentReport PRIOR_REPORT
```

This requires an existing, stopped, two-guest MeshMoE lab with owner/VM/disk/NIC/
private-switch identities matching the manifest, completed prior deployment and
no active setup or real-peer lock. It creates a fresh owned guest directory and
identities; prior immutable fixtures may be hardlinked after SHA-256 verification. Immutable
reuse is submitted as a bounded batch to avoid a management round trip per
weight; every destination is still hash-verified before inference. Both the
original guest-campaign and multi-guest-campaign reports are accepted for reuse
only with completed cleanup, terminated prior process and matching owned roots.
Both guests are prepared for both roles. Guest disks and private fixture files
are retained for reuse, so deployment can consume additional host disk space;
payload RAM budgets do not bound that disk growth. Even catalogs contain both remote
shards for role reversal; this campaign makes **no disjoint machine-storage or
capacity pooling claim**. The advertised/served inventories remain disjoint.

Both guests have 4 GiB RAM and two vCPUs. Coordinator and shard zero share one
guest; shard two is across the private virtual switch. Roles reverse for TLS,
persistent TLS and QUIC. The guest supervisor runs three owners, recovery after
abandonment, provider kill/restart, then a fresh owner context. One lane is
loopback; one crosses guests in each direction. No host-NIC/physical-LAN or
independent-hardware result follows from this topology. Different CPU allotments
also prevent isolating network cost by subtracting host and guest walls. Temporary guest-only
firewall rules are endpoint/port scoped, removed in finally; only owned binary
paths are stopped and initially-Off VMs are returned Off. No host drivers,
shared networks/servers, other guests, cloud resources or XDP are modified.

Raw reports include private identifiers: publish only explicitly allowlisted
numerical fields. [PERF-068](performance-index.md) is the single index of results,
failed trials, timing boundaries and remaining validation gates.

## Numerical evidence

[Allowlisted results](shared-multi-provider-results.json) retain every host window,
queue/backend row, per-step cache/prepare/compute/remote accounting and numerical
error summary. `benchmarks/summarize-multi-sessions.py --host RAW_SUMMARY` (repeat
for each window) plus `--source-commit HEX40 --output SAFE_JSON` exports only
known numerical fields and fixed metadata. Add `--guests CAMPAIGN_DIRECTORY`
with `--session-sha256 HEX64 --worker-sha256 HEX64` captured from the deployed
artifacts, only after all six pairs and cleanup pass. It rejects incomplete traces, changed
tolerances, missing failures/replay, payload overflow, retained contexts, invalid
numbers and incomplete guest cleanup. It validates saved reports, not the model
numerics independently; native inference already compares the full oracle.
The final export additionally accepts repeated `--final-host RAW_SUMMARY` for
same-build serial/parallel regressions, `--failed-guests PRIOR_DIRECTORY` for the
retained unsuccessful campaign, `--checks RESULTS_JSON` for all seven executed
code checks, and `--harness-commit HEX40` for the separate guest supervisor source.
`--source-commit` identifies the native build, which can precede documentation/
exporter commits. These options perform no inference or provisioning. The output
is written only after all supplied evidence validates. Unknown raw metadata is omitted; private raw reports must never be committed.

### Final same-binary host regressions

After guest shutdown and final compilation/checks, the updated native build
passes both shared serial and parallel paths at 336/168 MiB with persistent TLS.
Four accepted predictions take35.771111s serial and19.903922s parallel; sampled
combined peak2,305,863,680/2,305,765,376bytes. All capacity/auth/replay/position/
lease/cancel/fault checks pass, final contexts/K/V0/0. This is one serial-then-
parallel pair on an uncontrolled host, not a replicated speedup or directly
comparable with earlier exploratory cache windows. Exact binary hashes match
the guest deployment.92 accepted predictions pass across completed windows;
an additional16 accepted tokens from the initial failed campaign are retained
separately rather than counted as a completed window.

## Executed dedicated guest results

All six direction/transport pairs pass, 10 accepted predictions each (60 total),
three initial owners, abandonment recovery, deliberate shard-two loss and a
fresh context after restart. Every completed token matches the existing hidden/
full-vocabulary/greedy oracle. Three contexts remain below2MiB K/V; final retained
contexts/K/V are0/0 in every pair. Local decoded cache peak is336MiB; each worker
is configured168MiB. Both 4 GiB/two-vCPU guests finish Off, scoped temporary rules0/0,
no owned native processes remain. Native build `14fdbd6` and exact deployed hashes
are retained in the numerical evidence.

|Direction|Transport|First six tokens / three owners (s)|Disconnect-to-failed-context response (s)|
|---|---|---|---|
|A to B|TLS|47.484918|10.040773|
|A to B|Persistent TLS|36.658361|0.267734|
|A to B|QUIC|38.751145|2.049181|
|B to A|TLS|50.325649|10.044252|
|B to A|Persistent TLS|50.443949|0.362417|
|B to A|QUIC|49.270993|3.058971|

One window per pair, fixed order TLS/persistent/QUIC, same physical host and
uncontrolled background/OS caches: **no transport winner or physical-LAN speedup**
is established. The first-six window starts after three clients are admitted;
full trial walls also include initialization, recovery, idle waits and faults.
Failure response includes authenticated control/queue/backend work, not pure
transport detection. The transport deadline is10s, not an inferred network RTT.
Maximum actor queue waits range12.185..18.993s; these are measured after control
message decode and before serial backend dispatch, separate from network transit.

Sampled coordinator-side process RSS (including local shard-zero worker and
control clients) peaks2021..2038MiB; sampled separate-worker peaks191..196MiB.
Guest sampling is~200ms, host-side worker polling~500ms plus management overhead.
These separate maxima must not be added as a measured simultaneous peak; neither
is OS/VM total memory. No claim of full-process memory bounded by decoded caches.

The initial unsuccessful campaign is retained: TLS passed, but persistent TLS
recovery after its first six accepted predictions returned Windows10060 before
any deliberate kill. A deterministic test exposed near-expiry request admission;
renewing connections before a full request budget no longer fits passes both
transport unit tests and the complete guest rerun. The old failing layer/age was
not traced, so this is not a separately isolated causal timing attribution.
Per-lane counters now retain connections, reuse, failures and setup. They verify
one Describe plus exactly the declared expert attempts, without application
replay; only the intended provider loss fails in each completed persistent/QUIC
pair. Initial failed raw files are preserved privately and safe numerical
summaries are included in the results.

Initial deployment/integrity took340.419/711.056 s, with177/104 files reused and
1,298,144,921/2,304,730,017bytes copied respectively. The rerun reuses279 immutable
files per guest in batched management operations and verifies296 total files;
it takes109.669/98.501 s after boot36.712/48.264 s. Original preparation used
partial predecessor stores; the rerun has all weights present. This is not an
isolated batching A/B or inference improvement. Total successful setup/campaign/
cleanup is878.051 s; nested phase times must not be summed twice. Existing disks,
private weights/identities and unsuccessful evidence remain available for reuse.

## Remaining gates

Token requests currently share a serial backend, so queue wait can dominate
multi-user latency even when expert lanes overlap. Cancellation is cooperative
at request boundaries, not interruption of an executing numerical kernel.
Longer stable traces, varied prompts/context lengths, per-user fairness, bounded
batching, dynamic placement under mixed load and provider-side cache/queue/load
telemetry are separate work. Compare independent physical CPUs under equal
aggregate RAM and declared resource limits before increasing to4/8 and20–30nodes.
The current selected checkpoint files fit the host; capacity beyond one host
and true full-checkpoint loading are not demonstrated by these results.
