# Authenticated source-buffer reuse (PERF-087)

## Implemented scope

`RealCatalog` retains one reusable source allocation across expert-cache misses,
for both original BF16 and widened F32 execution. It reuses **allocation only**:
every miss rereads the file, computes the existing SHA256 against the trusted
descriptor, validates Safetensors and decodes owned tensors. No authentication
status, mutable mapping, new persistent weight cache or unverified bytes replace
these checks. A decoded-cache hit retains its existing snapshot semantics.

The source reader reserves from the bounded metadata length, reads that exact
length and checks EOF. Truncation/growth and digest/structure errors fail closed;
failed reads/authentication can discard the reusable allocation. Decode failures
may return allocation for reuse, never trusted tensor entries. Future use clears
and overwrites bytes and verifies again. No custom unsafe code or new production
dependency. SHA256 implementation and numerical kernels remain unchanged.

Source reuse is enabled by default. `catalog.set_source_buffer_reuse(false)`
disables it and drops the retained buffer; `true` enables a fresh buffer.
`catalog.source_buffer_capacity()` exposes retained byte capacity. This is one
buffer per catalog, shared by its F32/BF16 misses; callers with multiple catalogs
must sum them. It is **separate from decoded weight payload**: up to the catalog's
source limit plus allocator overhead may remain resident instead of transient.
No global RSS guarantee; dropping capacity need not immediately lower OS RSS.
Contribution/decoded-cache byte allowances remain unchanged. No prompt data or
activations enter this buffer; only expert source bytes. No production CLI flag.

Cloud-only `cloud-generate` supports `--source-buffer-reuse on|off` (default on),
local dispatch only, unique occurrence. Remote override is rejected before model
I/O because remote worker policy is not controlled by this experiment. Existing
cloud-lab environment/owned Linux bootstrap guard still applies. Results expose
policy/capacity. This option does not skip SHA256 or turn on model downloading.

## Local experiments and rejected alternative

[Preparation evidence](source-buffer-preparation.json) includes all samples and
executed checks. On the same Core i7-1355U, three samples per policy/shape, ten
forced misses per sample, medians for 12 MiB BF16 expert payload:

| Environment | Fresh allocation, ms | Reused allocation, ms | Less wall |
|---|---:|---:|---:|
| Windows | 364.559 | 342.531 | 6.0% |
| WSL Linux, native filesystem, static musl | 814.378 | 655.271 | 19.5% |
| WSL Linux, Windows-mounted files | 2987.463 | 2766.644 | 7.4% |

All outputs match exactly; every measured miss still hashes/decodes. These are
authored constant BF16 experts, warmed filesystem/application scratch, unpinned
local CPU, possible overlapping builds; no real-model speed claim. Parser,
profiling and output checks are inside wall. The mounted-files case is not
evidence for a native Linux storage stack. Source scratch is 12,583,152 bytes for
the large fixture; decoded resident payload stays 12,582,912 bytes.

Also compared SHA256 implementations on repeated authored 4 KiB/1 MiB/12 MiB
buffers: ring0.17.14 versus sha2 0.10.9, same digests. The 12 MiB median ring/sha2
ratio is 1.056 on Windows and 0.944 in WSL. This does not justify a portable
production switch. ring is a **dev dependency for the comparison only**, already
present in the networking dependency tree; native C/toolchain requirements apply
when building these examples/tests. Complete dependency notices remain required.
No SHA256 check was disabled, and no production crypto backend was changed.

Reproduce with release examples (new output directory required):

```text
cargo run --release -p mesh-model --example weight-integrity-bench
cargo run --release -p mesh-model --example source-buffer-bench -- NEW_DIRECTORY
```

Examples create only authored weights, never download a model. BF16 feature is
required for the source example and is included in mesh-model defaults. Use a
native filesystem when comparing native storage; no fixtures are auto-deleted.

## Real-checkpoint protocol and follow-up

The next bounded owned cloud campaign uses the same original pinned OLMoE and
Auto/dense-faer kernels, native one CPU. Compare allocation fresh/reuse at
420/4096 MiB, three reversed-order rounds plus separate paired profiles: sixteen
generations/four tokens each. Fresh application cache per process; OS cache is
uncontrolled. Require identical routes, tokens, cache metrics and native logits
between policies, then unchanged independent original-shard PyTorch checks on
all saved outputs. One unique four-step gold can be reused; not 64 gold runs.
Partial outputs are independently checked after failures, preserving failed
overall status. Actual capacity and source scratch policy must be reported.

Harness: `cloud-pilot/full_checkpoint/source_buffer_sweep.py`. Offline tests
cover complete execution, partial failure and insufficient count admission.
No paid campaign is launched by these scripts without the existing controller
and fresh global budget gate. Global authorized usage limit EUR50 includes
credit-funded usage; credits are not subtracted from the prospective gate.
Cloud numerical/performance results are pending at this preparation snapshot.


### First cloud attempt: authentication interruption

The stack was created, but cloud login expired during remote-command service readiness before model
staging/download or inference. Supervisor exited1; cleanup calls also received
expired-token errors. [Preserved gate](source-buffer-cloud-auth-gate.json).
No real-model performance observation. Cleanup-only exact-resource recovery is
prepared and requires renewed login; cleanup is not yet verified at this snapshot.
No duplicate campaign/retry was launched. Local successful tests remain distinct
from this operational failure.


### Verified recovery (2026-10-30)

After renewed cloud login, account/tag/stack identity and execution-role policy
were checked. All stack components, zero owned instances/volumes and temporary
role deletion were verified at10:28:05UTC. [Recovery evidence](source-buffer-cloud-recovery.json).
The failed attempt never staged or executed the model; no numerical/performance
result. Recorded node lifetime bound2556.898s; endpoint bounds2910.886/2870.679s.
These are resource lifetime upper bounds, not an inference or user-wait clock.
The scheduled stack-expiry fallback was present; the stack was already deleted
before the final manual verification. This does not remove the need to verify
cleanup and remove the externally created execution role.

cloud documents 15-minute rotating credentials, distinct from the overall login
session: the cloud CLI login guide.
The controller uses CLI credential export with a refreshable SDK provider, not
static copied credentials. Renewed short-token lifetime alone does not prove
an overall12-hour session or guarantee future authentication.


### Second attempt: Python checker compatibility, partial results preserved

[Partial evidence](source-buffer-partial-results.json) and
[independent checks](source-buffer-partial-independent.json): source `fd633e4`,
one pair at420MiB. Fresh21.236s /reuse18.016s for the four-token native wall,
identical cache metrics (211hits/813misses), routes and F32 logit bit patterns.
Both generations/eight predictions/402432 logits pass the original independent
PyTorch check, max abs9.298324584960938e-6. One unique four-step gold reused.
This is one pair, not a completed benchmark or evidence at4096MiB.

The campaign failed because its Python comparator used `zip(strict=True)` on
the Python3.9 cloud runtime. The error occurred before comparison completion;
post-collection bit checking does not change overall failed status. All stack
resources/zero instances/zero volumes/temporary role deletion verified10:49:41UTC.
Node lifetime537.843s, endpoints810.715/811.920s; no inference-speed interpretation
of these resource bounds. Receive/install88.286s, conversion98.291s, job251.633s
(nested); teardown173.733s separate. No Rust/kernel or checksum error observed.

The fix removes the unsupported keyword while retaining explicit four-step
length checks. An offline regression overrides zip with Python3.9-compatible
behavior: it fails on the original helper, passes after correction, and parses
the helper with Python3.9 grammar. All91 kit tests pass in0.891s. This is a
compatibility simulation, not a claim to have installed Python3.9 locally.
Future cloud evidence records actual Python version. No numerical tolerance,
length, cache-policy or integrity check was weakened.


## Validated cloud follow-up

See the [matched real-model result](source-buffer-cloud.md) for completed numerical,
performance and cleanup checks. Preparation and failed-attempt snapshots above
remain historical evidence, not the current cloud status.
