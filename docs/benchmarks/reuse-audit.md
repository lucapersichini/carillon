# Exact reuse census: preparation for real weights

PERF-078, 2026-10-29. Original tool validation used authored weights;
that initial stage measured no pretrained duplicate rates.
This is a read-only diagnostic, not a new inference backend or compression format.

Subsequent [executed real-weight cloud census](reuse-audit-real.md):16fixed OLMoE
experts show no within-expert row/32-block duplicates, but43.9982%theoretical
scalar grouping opportunity. No inference speedup measured. Resources and role
are verified deleted. Original authored validation below remains historical.

```sh
cargo build --release -p mesh-model --example catalog-reuse-audit --locked
target/release/examples/catalog-reuse-audit TRUSTED_CATALOG_DIRECTORY 16
```

On Windows use `target\release\examples\catalog-reuse-audit.exe`. JSON goes to
stdout; redirect to a new results file if desired. Inputs must be an existing
trusted `mesh-gated-catalog-v1` directory with its materialized expert bundles.
Use a prepared catalog from the existing cloud workflow; arbitrary HF checkpoint
directories are not accepted. The tool downloads nothing, writes no files,
executes no expert operations, changes no cache or adaptive decisions, and uses
no faer feature. Omit the command to disable. Errors produce no successful JSON.
Checksums come from the trusted catalog; a malicious manifest is not a trust root.

The explicit expert limit1..4096 selects an ascending prefix of materialized IDs.
Declared, materialized and audited counts are separate, including full-model
coverage. Partial catalogs and a bounded prefix are not a random or representative
sample. A default prefix of16 is a suggested diagnostic command, not an implicit
default or an admission that the first16 represent the model.

For each expert, audit exact **decoded f32 bits**, including BF16 widening:

|Count|What equality permits|What it does not establish|
|---|---|---|
|Unique full rows /32-value blocks for storage|Sharing identical coefficient sequences; length matters|Actual encoded bytes saved after indices, or identical operations|
|Unique row operations|Same coefficients and input scope; gate/up share scope, down is separate|Reuse between unrelated hidden vectors or between experts|
|Unique block operations|Also requires the same input offset|Reuse merely because blocks match at different offsets|
|Sum of per-row scalar groups|Candidate distributive expression `w*(x_i+x_j)` for equal weights|Fewer additions, faster lookup, bitwise equivalence or measured speedup|
|Zero blocks|Both signs of numerical zero reported as zero|Pruning is not implemented; signed-zero bits still remain distinct for equality|

Hash tables use full bit-key equality, not unverified digest equality. The
catalog authenticates each selected source again, validates tensors and dimensions,
then audits one expert at a time. No cross-expert duplicate/operation census is
performed, and no tensors/activations persist between experts. This complements
PERF-074..077, where actual operation kernels and runtime costs were measured.
Lower operation counts are only structural opportunities; grouping/reassociation
requires accuracy tests, and metadata/lookup/addition costs can erase the benefit.

Source bound64MiB per file in the command; decoded expert default32MiB
(maximum256MiB in the library),262144block records (maximum1048576),256MiB
conservative census envelope (maximum512MiB). Checked preflight precedes expert
file access. Logical envelope estimates census tables/row copies; it is not RSS
or allocator enforcement. Router loading, source/parser buffers and decoded
weights are additional. Catalog admission retains its existing32MiB router cap.
Larger experts may be refused; no partial within-expert statistics are emitted.
The library exposes `audit_expert_reuse` and `RealCatalog::audit_reuse` with
`ReuseAuditLimits`. It does not require enabling adaptive execution.

## Executed validation

Windows, Intel Core i7-1355U,34,029,125,632bytesRAM, Rust1.98.1,
Safetensors0.6.2, release binary. CPU/OS caches and load uncontrolled.
[Raw validation JSON](reuse-audit-results.json) includes normalized source hashes,
generic metadata, clocks and all authored cases. Reproduce on a trusted binary:

```sh
python benchmarks/check-reuse-audit.py --binary target/release/examples/catalog-reuse-audit --output NEW_DIRECTORY
```

Use the `.exe` path on Windows. Unlike the audit itself, this harness explicitly
creates a new output directory and authored fixtures; it refuses existing paths
and keeps files/results. Remove only that owned directory manually when done.
No external Python packages, model, network, cloud or credentials are needed.

Three cases, each with two256-input/512-hidden experts: repeatedF32, uniqueF32,
repeatedBF16. Each expert has393216coefficients,1280rows,12288blocks and1572864
decoded bytes. Repeated controls have2unique rows,1storage block but24different
block operations: matching weights at other offsets/scopes cannot share a dot.
Per-row scalar groups1280. Unique controls have1280unique rows,12288unique
blocks/operations and393216scalar groups. These are intentionally constructed
distributions, not predictions about a pretrained checkpoint.

All six audits match analytical counts. An additional one-expert prefix reports
incomplete coverage; the unique case covers its complete two-expert authored
catalog while repeated cases declare four but materialize two. Three expected
failures pass: limits0/4097 and corrupted expert SHA-256. Checks confirm the
auditor does not change fixture files; separate unit tests cover no cache mutation,
admission before file access, exact BF16 decode, signed zero, tail lengths,
different input scopes/offsets, scalar-only repetition and resource rejection.

Per-expert `elapsed_ms` includes file read, SHA-256, decode and census. It is
neither expert execution time nor an SSD bandwidth/cold-cache benchmark. Local
build/test/audit clocks and initial compilation correction are in PERF-078.
Real-model data remained unverified in that Windows run; hosted CI was not run.

Executed checks:313workspace tests,69faer library tests and one example test;
fmt, workspace build/default all-target Clippy and combined CPU/tokenizer model
Clippy pass. Raw evidence records exact clocks. The first compile found a
duplicate existing expert-ID accessor; it was removed in favor of the existing
API. No runtime assertion was relaxed.

## Next gate

The subsequent [cloud preparation evidence](reuse-audit-cloud-preparation.json)
validates the static x86_64-musl binary under Ubuntu22.04 WSL with56library tests,
one example test and all three authored F32/BF16 census controls, prefix and
integrity checks. The binary is1,026,832bytes; this is Linux-on-WSL validation,
not execution on cloud. The82-test offline cloud suite passes. Initial temporary
directory access and WSL toolchain/cache permission failures were resolved using
the workspace temp directory and existing dedicated build-cache owner, without
changing host permissions or installing software. PERF-078 retains the clocks.

The pilot configuration now accepts explicit `campaign_kind: "reuse-audit"`
with exactly one node and `full_checkpoint_download:true`;64GiB root and the
existing USD3 ancillary reserve minimum remain required. Missing/default kind
still accepts only the3/4-node inference pilot. Inference staging/run commands
reject diagnostic plans before I/O. Existing private private network, no public IP/SSH,
TTL/cleanup, source integrity and budget guards remain. This is a configuration
and conversion capability, not an assertion that a cloud campaign has run.

Cloud-only preparation module:
`python3 -m full_checkpoint.reuse_catalog --source VERIFIED_CHECKPOINT --output NEW_CATALOG`,
from the deployed kit root. It verifies pinned original files through the existing
loader and emits only experts0/1/31/63 from layers0/5/10/15 (16of1024), plus
the original concatenated routers. Selection is fixed, nonrandom and not
activation-weighted. It never installs PyTorch or executes generation. Then use
the audit binary against that catalog with limit16. Retain selection/catalog
checksums and result JSON. No whole-model repetition inference follows.

The existing authenticated source path needs six checkpoint files totaling
13,841,125,350bytes, even though only16expert bundles are converted. These bytes
must stay in the cloud. Range-only extraction is not substituted for full-file
SHA-256 verification. Reconciliation, pricing, resources and cumulative EUR15
budget must be checked afresh before provisioning; credits are not deducted
from that safety envelope. No hosted CI is needed to build the local Linux tool.

Run this against authenticated materialized expert bundles in a separately
authorized cloud session, preserving revision, coverage, dtypes and raw results.
Compare with runtime admission thresholds and exact row/block/scalar opportunities
before selecting real-expert faer/CSE timing candidates. Only then evaluate full
generation accuracy, amortization and peer dispatch. No cloud campaign is started
or authorized by this preparation, and existing budgets are unchanged.
