# Full checkpoint generation: cloud-only pilot results

> **Historical report.** It describes cloud orchestration scripts (provisioning, staging, launchers) that are not part of this repository. The results, hardware and limits recorded here are kept as evidence; the programs that ran on the machines are in this repository.

Current follow-up: the [CPU comparison campaign](cloud-cpu-baseline.md) passes
15local backend samples, all four fault checks and one distributed QUIC recovery.
All61predictions/3,068,544logits match the independent oracle and cloud cleanup
is verified. It does not repeat the transport performance comparison below.

Historical 2026-10-27 status: 15 full-checkpoint native generation samples pass independent
PyTorch checks across local, persistent-TLS and QUIC serial/parallel execution:
60 predictions, 3,018,240 logits, unchanged tolerance and identical greedy IDs.
That fault/recovery campaign remains **incomplete**: the silent-peer
QUIC assertion rejected the returned timeout representation, so recovery did
not run. All dedicated cloud resources and the temporary role are deleted and
verified. Earlier failed campaigns remain below as historical evidence.

The existing real-model oracle uses a pinned two-step trace. That validates
important numerical/network paths but does not demonstrate arbitrary-prompt
inference with the complete checkpoint. The new library `GreedyModel` removes
the fixed-token assumption from the generation loop. It accepts arbitrary valid
prompt IDs, evaluates the final prompt position, feeds back each greedy token,
and retains per-request K/V through existing transactional grouped appends.
Each request owns an isolated session. EOS is included in the returned tokens
but is not fed back. Exact logit ties select the lowest vocabulary ID.
Observers run before cache commit and can reject a result; prior external
provider/observer side effects cannot be undone. No automatic retries occur.

## Location constraint

The user requires real-model downloads and execution exclusively in cloud.
Local preparation may compile code and exercise tiny synthetic fixtures only.
No real-model run on the local workstation or dedicated Windows guests is
part of this experiment. This is an experiment policy, not a new restriction
on the portable production library.

## Bounded campaign design (partially executed)

Retain Apache2 OLMoE `allenai/OLMoE-1B-7B-0924`, revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`, whose architecture already has a
validated two-step fixture. Metadata inspected at that revision specifies
16 layers,64 experts/layer,top8 routing,hidden2048 and vocabulary50304.
The three-shard Safetensors index reports13,838,323,712 source bytes.
This is a base completion model; do not present it as an instruction/chat model.

Prepare three short generic prompts and greedy continuations of at most four
new tokens. Load all expert metadata and full embedding weights; routing must
select experts from actual activations, with no stored expected route driving
execution. Compare native tokenization, every last-position full-vocabulary
logit vector and greedy IDs against a pinned independent reference. Reference
Python is a cloud test dependency, not a production runtime dependency.

Start with a bounded three-node private pilot and the existing pinned mTLS
identities. Compare serial/parallel placement and preserve full logits for independent
validation before accepting performance conclusions. Separate initialization/download,
cold loads, warm expert execution, communication, queueing and token latency.
Export numerical evidence with generic metadata only. Capacity pooling is a
separate success criterion from faster inference.

## Provisioning constraints

- The separate full-checkpoint loader/converter/reference jobs are implemented;
  validate their behavior against real source weights in the owned cloud pilot.
  The existing fixed-trace campaign remains a separate unchanged workload.
- Download the roughly13.84GB checkpoint in cloud using the optional pinned
  serverless function-to-object-storage bridge. Private peers retain object storage/remote-command service endpoints, no public IP,
  NAT, IGW or general Internet route. The bridge is outside the peer private network and
  streams vendor data into exact owned bucket prefixes with SHA256 verification.
  No weights or executables are uploaded from the operator workstation.
- Use the exact verified CI artifact commit. The legacy five-member bundle
  remains unchanged; a separate six-member cloud bundle is built and validated.
  Dispatch the opt-in staging workflow to move both archives directly from a
  GitHub runner to two checksum-bound, short-lived presigned object-storage PUT keys.
- Recheck account, quotas, available capacity and live pricing before creation.
  Preserve the cumulative15EUR conservative spending ceiling. Credits are not
  proof of coverage: the read-only the provider's cost report check returned
  DataUnavailableException, so net credit/cash attribution is unverified.
- Account for model storage, data transfer, egress infrastructure, staging,
  reference runtime and automatic teardown within the remaining envelope.
  Do not provision nodes while implementation is incomplete.

The read-only preflight found no owned pending/running/stopping/stopped pilot
instances and an non-interruptible Standard quota of16vCPU at the time of inspection.
These observations are not a reservation or a guarantee of future capacity.
No new paid resource was created for this preparation.

## Reproduction of implemented component

`cargo test -p mesh-model --lib generation::tests` exercises only tiny tensors.
The API accepts1..128 prompt IDs and1..64 newly predicted IDs, explicit EOS and
separate payload limits. Embedding/head shapes and IDs are validated; resident
weights, provider/cache allocations, transport, allocator metadata and observer
copies remain separately accounted. The head budget includes one copied hidden
row and head workspace; only the final position is projected over vocabulary.
The returned context count excludes the last predicted token. There is no
checkpoint loader, free-form CLI or cloud launch command introduced here.

## Exact optional execution path

Prepare a fresh private pilot configuration with `full_checkpoint_download:true`,
`root_gib:64`, three explicitly authorized non-interruptible nodes and at least USD3
`other_cost_reserve_usd`. The reserve includes bounded serverless function invocations,
object storage/API traffic, taxes/rounding and uncertainty; it is not a quoted charge or
hard billing cap. Defaults for older plans remain unchanged. Re-run current
account/quota/pricing preflight before apply. Freeze the plan only when artifacts
and cost envelope are ready: its lifetime includes staging and downloads.

From a clean checkout of the exact successful main/dispatch artifact commit:

```text
python cloud-pilot/full_checkpoint/run_campaign.py --directory .local-lab/NEW_PLAN --artifact-directory .local-lab/VERIFIED_ARTIFACT --artifact-run RUN_ID --source-commit FULL_COMMIT --execute
```

This operator entry point requires cloud CLI2, GitHub CLI, and a local the provider SDK SDK
solely for presigning. It never uploads archive/model bodies from the operator:
GitHub downloads its own successful CI artifact and performs two signed PUTs.
URLs are limited to exact owned keys, expected content lengths/SHA256 and
AES256 encryption, expire after30minutes, and are masked in workflow logs.
They are temporary write capabilities; do not publish workflow inputs/logs.
The private plan/raw results retain account/endpoint information locally only.

The opt-in stack adds one1536MiB Python serverless function with900s maximum per invocation,
a dedicated log group/role and multipart cleanup permissions. The source
allowlist `cloud-pilot/full_checkpoint/sources.json` fixes official URLs,
SHA256 and lengths for six checkpoint assets plus CPU reference wheels. At most
three downloads run simultaneously; failures cancel pending downloads and join
in-flight calls. There is no automatic HTTP/operator retry or alternate source.
A failed/truncated/mismatched source is aborted before multipart completion.
Owned stack teardown also aborts unfinished multipart uploads.

The coordinator downloads original shards, verifies full hashes, converts all
1024 BF16 expert bundles and the complete dense tensors without loading remote
code, and publishes converted bundles inside cloud. Workers receive only their
256-expert modulo-four shard plus catalog/router. Dense weights/odd experts stay
on the coordinator. All original weights are initially available there for the
local baseline/reference: this campaign is not proof of a model too large for
one machine. Original plus converted disk payload is about twice checkpoint
size, separate from OS/packages/results. Python mmap is a converter/reference
implementation detail; the production Rust loader still uses bounded reads.

`cloud-generate ROOT PROMPT NEW_TOKENS local|serial|parallel IDENTITY CONFIG
--cloud-lab` requires Linux, the dedicated pilot bootstrap marker and
`MESH_MOE_CLOUD_LAB=1`; it refuses to run on the operator's Windows workstation.
The example accepts1..4 new tokens and up to64 prompt tokens/512UTF8 bytes.
It is not exposed through the production CLI. Native budgets: dense payload
less than2GiB, coordinator expert cache420MiB, KV32MiB, stack scratch256MiB,
embedding scratch1MiB and head scratch4MiB. These do not bound whole-process RSS;
Linux VmHWM is reported separately. Worker services have4GiB cgroup memory and
350%CPU ceilings,1800s lifetime, and exact pinned identities. Their shared cache
persists across requests; the coordinator process is fresh for each sample.
Thus warm worker state and OS page caches must be disclosed in comparisons.

The bounded sequence is three prompts × local baseline, then serial/parallel
on persistent TLS and QUIC: fifteen comparison samples, up to sixty predicted
tokens, plus a one-token QUIC recovery sample after the failure checks. Missing/stalled peers must fail within request deadlines. Deliberate
stall services bind only the owned worker interface, have100s lifetime/64MiB
memory, and must remain active until the client reports an explicit timeout.
All worker/helper services are owned by the dedicated nodes and removed by
stack deletion. Plain one-shot TLS remains covered by earlier cloud tests;
this campaign selects persistent TLS and QUIC to keep scope/cost bounded.

The development reference pins CPU PyTorch2.5.1+cpu and NumPy1.26.4. It reads
original BF16 tensors and recomputes full prefixes in F32, with four CPU threads,
independent of native K/V and converted bundle loading. Independent gold logits
may be reused for identical prompt IDs/step counts; every sample is compared
directly to them with unchanged1e-4 absolute +2e-4 relative tolerances and exact
greedy IDs. This is a handwritten PyTorch reference, not a Transformers full
model runner or a production Python dependency. Prompt-tokenizer behavior uses
the already pinned/validated Rust tokenizer; this run does not independently
revalidate text tokenization in Python.

First-step timing includes remote connection setup after dense initialization;
step intervals stop before copying logits into observer JSON. Reported whole
process walls include startup/output handling. Remote invocation timers combine
transport, remote queue/load/compute; they are not wire-only RTT. Group/lane
intervals overlap, so do not add nested counters. Coordinator cache statistics
exclude worker caches. Native comparisons are pilot observations, not sustained
throughput estimates or evidence for20–30 peers. No RDMA, XDP or GPU is added.

Disable by omitting the opt-in flag/example/staging workflow. To stop a live run,
collect results and delete only its frozen owned stack; verify deletion of
instances, volumes and all stack template resources. No shared role/network,
local VM, host driver or desktop component is changed.

The local baseline dispatches experts serially with the reference kernels. It
is not an optimized four-core local baseline. A distributed advantage over this
baseline alone cannot establish an advantage over the best local CPU execution;
matched local parallelism and equal memory/cache budgets remain a separate
required follow-up before a general scaling claim.

Full-checkpoint preflight additionally requires operator `access-policy action`
(read-only simulation): nine required object-storage operations must be allowed and three
unwanted cases must be denied before provisioning. Instance ListBucket access
is limited by `storage permission` to checkpoint/converted-weight/wheel directories in
the owned bucket; deletion of objects and PUT of runtime artifacts stay denied.
Multipart abort is allowed for converted weights only. The lab shares an
instance role across its three trusted nodes; its converted-weight write grant
is not an exclusive coordinator identity or a public-peer security boundary.
Live model loading and inference must still pass independently of this check.

On a Windows operator, `run_campaign.py ... --execute --keep-awake` explicitly
requests temporary SystemRequired and ExecutionRequired power states through
PowerCreateRequest/PowerSetRequest. Default is off; omit the flag to disable.
The option requires Windows and AC power before entering the campaign. Requests
are released on normal/error exit and by process-handle cleanup, with no power
plan, driver, display or screen-lock configuration changes. Keep AC connected
and the laptop lid open: explicit sleep/lid actions override requests, and on
Modern Standby/DC the OS may terminate requests after five minutes. Linux
operators must omit the Windows-only flag. It prevents ordinary idle suspension;
it is not a substitute for cloud-resident supervision or an independent expiry.
Reference: [Microsoft PowerSetRequest](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-powersetrequest).

Control-plane the cloud CLI calls now use5s connect/20s read timeouts, one attempt,
and the existing90s process deadline. Explicit long-running synchronous serverless function
invocations retain their separate910s read/930s process bounds. Suspend can
pause local scheduling despite timers: external stack expiry remains mandatory.

The operator requires the provider SDK for checksum-bound URL signing; this is
a workstation supervision dependency, never a Rust runtime dependency. The
supervisor checks imports before provisioning. Use the prepared Python SDK
environment (tested the provider SDK/botocore1.43.118), rather than assuming every Python
interpreter has it installed. Missing SDK support aborts before paid resources.

## Earlier partial cohort:2026-10-27

Source bda88c1991172b24a42d8f275d78cddd611a0cdc, CI artifact40560019944.
Three 4 vCPU / 32 GiB (Intel Xeon Platinum 8375C) nodes,4vCPU/32GiB each, Linux2023,64GiB gp3 block storage per
node, private same-AZ cluster placement. Exact CPU model was not captured beyond
the instance type. Native reference F32 computation uses BF16 source weights.
No GPU, RDMA, XDP or quantization experiment was added.

All18selected source assets passed size/SHA verification. All1024experts and
the complete dense tables were converted; converter wall97.5027045s, payload
13,845,285,163bytes. This converter timer excludes the surrounding source
transfer, package setup and converted-weight distribution. Workers each received
256disjoint experts. The coordinator retains local copies for the local baseline
and independent reference, so this is not proof of exceeding one-node capacity.

One four-token continuation per prompt/mode in this cohort; generation wall in
seconds, excluding dense initialization:

| Prompt | Local serial | Distributed TLS serial | Distributed TLS parallel |
| --- | ---: | ---: | ---: |
| The capital of France is |36.090|35.279|20.768|
| Rust is a programming language |38.690|37.826|22.876|
| Once upon a time |31.835|31.906|18.579|

Continuations are respectively ` Paris.\n\n`, ` that is designed to`, and
`, there was a`. Every remote sample used both workers. All generated IDs and
all four50304-value logits vectors per prompt match the native local sample
exactly: six comparisons,1,207,296values,max absolute difference0. This checks
native distributed/local agreement, **not independent model correctness**.
Three native local samples are reused as comparison baselines; no PyTorch gold
was computed. The [sanitized JSON](cloud-full-checkpoint-final-partial-20261027.json)
contains step timing, coordinator RSS/cache metrics, grouped/transport counters
and exact comparison counts without cloud access identifiers.

Parallel elapsed time is lower in these observations, but the local baseline
is serial and uses reference kernels. Worker/OS caches persist across ordered
samples, there is only one sample per prompt/mode in this cohort, and there is
no ABBA ordering or matched optimized local parallel baseline. No general
scaling/speedup, production token throughput or QUIC advantage is established.
The earlier separate nine-sample cohort is retained in
[its own evidence](cloud-full-checkpoint-partial-20261027.json); it is not an
interleaved repeat within this cohort. Dense initialization, native step timers,
remote-command service job time and cleanup clocks have different boundaries.

After the nine positive samples, the disconnected persistent-TLS peer produced
an expected connection-refused failure. The silent TCP helper then bound
successfully after the address-reuse change. Its client stopped with Unix OS
error11/`WouldBlock`; the remote-command service job took13.045s, including process startup and
control overhead. The test requires explicit timeout wording and rejected this
result. The transport's `DeadlineStream::transfer` propagates this OS error in
the non-cancellable path. Rust documents that a socket read/write timeout may
return `WouldBlock` on Unix and `TimedOut` on Windows: see
[the standard-library timeout documentation](https://doc.rust-lang.org/std/net/struct.TcpStream.html#method.set_read_timeout).
This supports a platform-specific error-classification diagnosis; it does not
turn the failed assertion into a passed timeout test. Do not globally classify
all WouldBlock errors as deadlines: session admission also uses it for busy
state. The post-campaign correction below normalizes at that blocking deadline-stream
boundary and preserves unrelated resource/busy errors.

The supervisor aborted immediately on that failed assertion. QUIC generation,
QUIC failure checks, recovery and the independent-reference job never ran.
Planned16samples/61predictions became9samples/36predictions. No numerical
reference tolerance was relaxed. Future campaign design should preserve and
validate completed positive samples even when a later fault assertion fails,
so failure tests do not prevent collecting independent correctness evidence.
The local corrections below address this failure path; they are not a new
cloud validation result or authorization for another run.

Failure19:30:53UTC; collection completed and deletion requested19:31:53;
verified complete deletion19:46:25UTC. All tagged instances/volumes are gone,
all stack resources deleted, and the separate temporary execution role was
subsequently deleted and checked. Deletion took about14m32s, largely waiting
for private network endpoints; this is control-plane teardown, not inference latency.
The earlier setup failures are also cleaned and retained in PERF-071. Billing
and actual credit application are still unverified; estimates are not invoices.

## Post-campaign timeout and supervisor corrections

The blocking `DeadlineStream` now explicitly restores blocking socket mode and
normalizes OS read/write timeout kinds (`WouldBlock` or `TimedOut`) to `TimedOut`
with request-deadline context. This applies to TCP and TLS socket I/O only;
non-timeout I/O errors and separate session/provider/QUIC busy admission retain
their existing meanings. Cancellation polling still observes the absolute
request deadline and stop flag. Failed I/O is not replayed. There is no new flag,
wire-protocol version, numerical change or default timeout-budget change.

Within the existing opt-in full-checkpoint supervisor, an ordinary generation
or fault-test exception now attempts one independent-reference job for the list
of successfully saved samples, if nonempty. The original error is always
re-raised: partial numerical success never makes the whole campaign pass.
Reference mismatches, unavailable control plane or insufficient lease are
recorded as partial-reference failures without masking the original error.
KeyboardInterrupt/SystemExit skip this reference work and go directly to cleanup.
The complete successful path still validates 16 samples / 61 predictions once.

This can extend a failed campaign by the existing reference-job budget, at most
1,200 seconds. Invocation still requires timeout + 60 seconds before the frozen stack deadline;
no deadline/TTL extension, new node, extra model download or automatic campaign
retry is introduced. Cleanup and cost guards remain in place. Disable this
behavior by not executing the opt-in campaign; there is no separate switch
that silently drops partial validation. Keep the original failure and the
partial-reference phase/result when reporting an incomplete experiment.

Local synthetic tests cover both platform error kinds for read/write, unrelated
I/O errors, restoring blocking mode, cancellation, a stalled TCP request and a
stalled TLS handshake. Offline supervisor tests cover 9 completed samples after
a fault failure, reference failure/insufficient lease, zero completed samples,
operator interruption and the complete 16-sample path. These tests do not load
real checkpoint weights or call cloud. The historical cloud results above are
unchanged: QUIC/recovery/independent full-checkpoint correctness still require
a separately authorized future cloud campaign.

## Independent-reference cohort: 2026-10-27

Source ad565b8de318e3c271c4977fee22fd8b45dbeaa6, CI artifact 40579322189.
The same three-node 4 vCPU / 32 GiB (Intel Xeon Platinum 8375C) private topology, expert placement and native
budgets as above. Pinned full checkpoint downloaded/converted within cloud;
18 selected sources verified. Converter wall 97.441084331s, excluding surrounding
transfer/setup. All 1,024 experts available; each worker receives 256 experts.
No model weights or executable bodies were uploaded from the workstation.

Three prompts × five modes completed, four greedy tokens each. Generation wall
in seconds excludes dense initialization (2.412..2.452s):

| Prompt | Local serial | TLS serial | TLS parallel | QUIC serial | QUIC parallel |
| --- | ---: | ---: | ---: | ---: | ---: |
| The capital of France is |36.116|35.365|20.948|35.592|20.887|
| Rust is a programming language |39.253|38.026|22.911|38.265|23.145|
| Once upon a time |32.204|32.270|18.748|32.358|18.825|

All 12 distributed samples used both workers. Outputs/greedy IDs agree with the
local mode and the independent reference. The continuations remain ` Paris.\n\n`,
` that is designed to`, and `, there was a`. JSON evidence includes per-step
clocking, cache/RSS, lane/transport counters and SHA256 of original raw records:
[reference-validated samples](cloud-full-checkpoint-reference-20261027.json).
No raw endpoint/account/host/operator identifiers are published.

Independent CPU PyTorch 2.5.1+cpu, four threads, recomputed full prefixes from the
original pinned BF16 shards with F32 arithmetic. All 15 sample records match;
60 full 50,304-value vectors compare directly with absolute 1e-4 + relative 2e-4
thresholds and exact greedy IDs. Largest absolute discrepancy 4.00543212890625e-5.
Three unique four-step gold continuations were computed and reused across modes;
this is 12 unique gold predictions and 60 direct native/reference comparisons,
not 60 fresh independent model executions. The reference is handwritten PyTorch,
not an official Transformers runner; production Rust has no Python dependency.

The three unique reference-record compute walls were 4.403373s, 4.784340s and
3.917578s. These exclude source validation/import/setup and differ from native
initialization/cache/prefix/batching clocks. Reused-gold records are comparison
work, not model inference. Do not report them as backend throughput or a fair
speedup. They reinforce the need for a matched optimized local baseline before
scaling: current native local dispatch is serial with reference kernels.

TLS parallel observations are lower than this serial baseline. QUIC/TLS
parallel differences change sign by prompt and are small in this pilot; a
single ordered observation per mode/prompt with uncontrolled worker/OS caches
cannot establish a transport winner or statistical significance. No 20-node,
concurrent-user, long-context, quantization, GPU, XDP or beyond-one-node capacity
conclusion follows from these short continuations.

The disconnected TLS case passed with connection refusal (2.484854s whole
native process). The silent TLS case passed with `TimedOut`/request-deadline
context (12.981589s), and the helper remained active through the timeout then
stopped successfully. These clocks include dense startup, not pure transport.
The disconnected QUIC case also produced an expected failure (5.499954s).

The silent QUIC helper bound successfully, but its client returned
`Custom { kind: Other, error: TimedOut }`. The remote-command service job took 5.648s. The checker
accepts text containing `timed out`, `timeout` or `deadline`; the compact
`TimedOut` spelling is rejected, and the underlying QUIC connection timeout is
still wrapped as generic Other. That assertion remains failed; it is not
retroactively passed by broadening the checker. Post-fault helper-liveness and
the one-token recovery sample did not execute. Future work should preserve
structured timeout kinds/context at the QUIC connection boundary and add a
synthetic silent-UDP regression before another paid campaign.

The new supervisor nevertheless validated all 15 completed samples, reporting
partial numerical success at 21:42:02 UTC and then re-raising the original fault
failure. Thus numerical validation succeeded while the overall campaign failed.
Do not relabel this as 16 samples or 61 predictions. No recovery success is claimed.

Launch 21:13:12 UTC, cloud source phase 21:21:25..21:23:29, checkpoint ready 21:27:20,
reference job 21:41:24..21:42:02. Reference phase 37.827628s includes remote-command service/job setup
and verification beyond the individual reference-record clocks; it is not
wire RTT. Collection completed and deletion requested 21:43:56; verified deleted
21:48:30 UTC (about 4m34s teardown). Zero active instances/volumes, all stack
resources deleted, temporary execution role deleted and verified. No duplicate
campaign or paid retry was launched.

the provider's cost report before launch reported estimated gross usage USD0.867814056 and
corresponding credits -USD0.8678140562. That view covered only already-posted
usage; recent tests remained largely unposted. This confirms credit use for that
portion, not the final charge for this campaign. Budget envelopes remain
conservative forecasts rather than invoices.

## Local QUIC deadline and diagnostic corrections (2026-10-28)

The captured cloud cohort above remains incomplete. The subsequent local fix
recognizes typed Quinn `ConnectionError::TimedOut` causes, including nested
read/write/read-exact wrappers, and returns `io::ErrorKind::TimedOut` with QUIC
connection-deadline context. The existing outer application deadline remains
`TimedOut`. Other Quinn causes remain generic I/O errors; separate busy/admission
errors are unchanged. No text matching, new timeout budget or automatic request
replay is introduced. Remote expert-context wrapping now preserves the I/O kind.

The cloud-only `cloud-generate` example now exits nonzero with one JSON stderr
record: schema `mesh-cloud-generation-error-v1`, `code` and `message`. Examples
of codes are `timed_out`, `busy`, `connection_refused`, `permission_denied`,
`invalid_input` and `other`. Message text is bounded to 2,048 Unicode characters;
this diagnostic is local process output, not a peer protocol or retry instruction.
Successful generation JSON on stdout is unchanged. No production CLI flag or
peer wire-protocol change is made.

The matching lab job reads the complete structured record (maximum16KiB UTF-8).
A timeout assertion requires exactly the `timed_out` code. Other deliberate
connection-failure cases accept only explicit connection/deadline categories;
busy, authorization, configuration and generic failures cannot count as a
passed disconnect test. Success exits, partial stdout, legacy free text,
malformed/unversioned diagnostics and oversized output fail closed. Matching
binary/job artifacts must be deployed together; no legacy substring fallback
silently accepts an old executable. Do not loosen the historical failed gate.

Synthetic Windows loopback tests bind a silent UDP socket, exercise Quinn's own
idle deadline before an 8-second request budget and a separate 30ms outer
request deadline, then start an authenticated peer on exactly the former port.
The same client succeeds on the next explicit Ping; counters show one failed
setup and one successful new request without cached/replayed work. Additional
tests cover nested timeout causes, unrelated errors, misleading message text,
busy admission and bounded Unicode JSON diagnostics. Loopback is used only for
correctness: these timings are not physical LAN or kernel-bypass measurements.
The cloud-example diagnostic tests are included in Windows/Linux CI without
running its model-loading entry point. No real checkpoint is executed locally.

This completes the local regression/correction part of R1. Full-checkpoint
silent-QUIC helper liveness and post-fault generation recovery still require a
separately authorized future deployment test. The historical 15-sample numerical
validation is unchanged; no new cloud campaign or performance improvement is
claimed by these local changes.

The initial Windows CI revision of this regression timed out only on the
recovery request; timeout classification had passed. The synthetic server had
an attempted-handshake cap of one and no worker-readiness rendezvous. Its
revised setup acknowledges worker startup and permits two attempted handshakes,
allowing an in-flight pre-restart Initial plus the new authenticated request.
The client still makes exactly two explicit invocations, with unchanged
8-second/30ms failure budgets and 3-second recovery budget; no replay/retry or
production serving-limit change is added. The helper is explicitly stopped and
joined. Late packets/startup scheduling are possible causes of the observed CI
failure, not independently proven from its log. The failed CI run is retained
in PERF-071; the same Windows feature suite is rechecked after this test fix.


## CPU backend comparison preparation

2026-10-28. This is code preparation after the historical cohorts above, not a
new executed cloud result. Optional `mesh-peer/faer-cpu` propagates the CPU
backend to the real catalog and dense attention/head. Per-call catalog selection
uses the same verified cached weights/model identity and existing payload guards;
execute/infer default to reference. One numerical thread,420MiB expert cache,
4new-token/context limits and all cloud/environment/bootstrap guards remain.

```sh
cargo build -p mesh-peer --example cloud-generate --features faer-cpu --locked
cloud-generate --cpu-capabilities
# Only inside the owned cloud pilot; explicit local execution role:
MESH_MOE_CLOUD_LAB=1 cloud-generate ROOT PROMPT 4 local IDENTITY CONFIG --cloud-lab --cpu-backend faer
```

Omit backend/select reference to restore old behavior. model-generation-only
builds offer reference/matrix; faer requires its feature. Capabilities are safe
metadata without model I/O on any OS. Non-reference serial/parallel reject before
load: remote workers do not yet advertise this numerical policy. Normal peer
CLI/protocol/defaults stay unchanged. New remote-command service job cpu_backend defaults reference,
validates choices before any config/child work, passes the explicit selector and
checks the returned policy before saving. Use native and jobs from the same
artifact revision. Generation-v1 JSON adds cpu_backend/kernel_threads/cache_budget_bytes.
Existing fault/reference/timeout contracts remain unchanged.

The static cloud artifact workflow builds the faer-capable cloud example and
probes it, while standard runtime/worker builds retain their existing selection.
CI performs no pretrained load or cloud launch. Local synthetic catalog tests
change backend after deleting the source file to prove a cached verified
snapshot remains reusable without reread; IDs, guards and default arithmetic
are preserved. Parser tests cover unavailable feature/unknown/mixed dispatch.

Before execution, reconcile cumulative gross costs without deducting credits,
check current authentication/quotas/prices, freeze artifact/model, prompts,
precision, resource allowance and teardown deadline. Use identical cache/source
conditions and rotate backend order; separate init, loading/cache metrics,
first-token and subsequent decode. Compare all logits/greedy IDs against the
independent oracle. Current remote-command service job/reference limits still apply; this does not
silently enlarge a cohort. The420MiB catalog cache can cause churn, so retain
miss/eviction counters and do not call this a resident-kernel benchmark.
Real checkpoint download/execution remains cloud-only; no workstation upload
of model weights. The expired cloud session prevented fresh cost verification
in this preparation session, so no new campaign was launched. Prior cloud
failure/recovery and synthetic faer evidence remain separate.


## Bounded CPU baseline campaign profile

Optional controller `--cpu-baseline` preserves the default historical campaign
and all launch/budget/expiry/cleanup gates. It requires the new exact static
artifact, including route-trace capability, verified on the coordinator before
model download. Frozen plan: first prompt repeated three rounds with reference,
matrix and faer rotated through each slot once (9samples), then the other two
historical prompts once/backend with rotated order (6samples). Thus15local
four-token requests, five per backend; only the first prompt has3repetitions per
backend. Cache resets per native request, existing420MiB limit and one numerical
thread, same shapes/model/revision/inputs. OS page cache/order remain uncontrolled.
This is not a full resident-store or four-core optimized CPU claim.

All local records must declare the exact backend/cache/thread allowance and a
well-formed complete16-layer, top8 route trace under the bounded context. Traces
must agree for identical prompts across repeats/backends; changed work fails the
campaign while retaining completed samples for the independent oracle. Native
trace collection adds bounded observer metadata uniformly to all modes, within
reported wall time; it is not a new network protocol or arbitrary user trace.

The same four TLS/QUIC disconnect/silent-peer checks follow. Bootstrap then stop
the owned worker services before each fault profile; the post-fault QUIC request
uses reference policy on all peers. This adds one recovery token:16samples,
up to61predictions and3,068,544logits, within existing16-record oracle admission.
No tolerance or deadline is relaxed. Partial successful samples still reach the
independent reference after ordinary failures, preserving the original error;
operator interruption proceeds directly to teardown. No retries/extra campaigns.
The profile is preparation until real results are separately recorded.

Route sequences are saved in full result files; normal remote-command service replies omit them to
preserve legacy output size. The frozen short-prompt CPU jobs explicitly request
route_evidence; replies are bounded at20KB after saving the complete result.
This avoids truncating the remote-command service control channel for longer ordinary requests.
