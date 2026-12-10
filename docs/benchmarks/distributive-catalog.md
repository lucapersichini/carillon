# Real-expert distributive execution versus faer

PERF-079, 2026-10-29. Authored controls and the real16-expert cloud comparison
are executed. All numerical checks pass; this grouped kernel is slower than faer
and is not promoted. The original method and preparation evidence follow.
No production backend/default is changed.

## Executed real-expert comparison

[Raw results/verification](distributive-catalog-real-results.json), measured
source `f2fc373`. One Linux cloud 4 vCPU / 32 GiB (Intel Xeon Platinum 8375C) (4vCPU/32GiB), Xeon Platinum8375C,
static Rust1.98.1 musl binary. Exactly the same authenticated16-expert catalog
as PERF-078: OLMoE revision `6d84c48581ece794365f2b8e9cfb043c68ade9c5`,
experts0/1/31/63 in layers0/5/10/15. The catalog checksum and each expert's exact
scalar group count match that census. Fixed/nonrandom subset, not all1024experts
or a routing-weighted sample. Native BF16 sources widened exactly to f32 for
both methods; no new quantization.

|Per-expert measurement|Observed range across16experts|
|---|---:|
|Faer median full-SwiGLU call|0.896457..0.958057ms|
|Distributive median full-SwiGLU call|24.541424..24.682153ms|
|Grouped/faer median latency ratio|25.6872..27.4715times slower|
|Dense f32 weight payload|25,165,824bytes|
|Grouped weights/indices payload|40,745,048..40,837,760bytes|
|Grouped/dense payload ratio|1.619063..1.622747|
|Verified source load/decode|28.177870..29.576030ms|
|Builder copy/validation|12.294151..13.762209ms|
|Group construction|598.192892..703.784740ms|

Zero of16experts shows a grouped median win or a10%gain in every paired round.
There are10windows per method per expert (5rounds,2windows each),320windows and
5120timed calls overall. The median of the16per-expert latency ratios is26.4793;
it is not a whole-model aggregate. The43.9982%reduction in theoretical multiply
count does not translate into measured acceleration here. Both the extra cold
construction and slower hot calls work against amortization under these conditions.
Per-call medians above are medians of10window-average latencies per method and
expert, not a histogram of5120individually timed calls.

The group representation carries a value and offset per group plus input-column
indices, so it is61.9..62.3%larger than the dense f32 payload. This implementation
also executes variable-length indexed sums; exact CPU/cache/branch attribution
was not profiled. No claim that every possible distributive kernel must lose.
Process peak RSS98,944KiB (96.625MiB), measured for the single Rust benchmark
child, includes both representations, builder/allocator/outputs and router.
There is no independent per-method RSS A/B or enforced RSS cap.

All128input-vector checks pass against the native Rust scalar reference and
pairwise faer/grouped outputs:262144output components per comparison,
786432component pairs across the three comparisons. Max absolute differences:
faer/reference7.450580596923828e-7, grouped/reference1.3113021850585938e-6,
grouped/faer9.834766387939453e-7; fixed1e-5absolute+2e-4relative tolerance unchanged.
Input vectors are synthetic; full Transformer activations, greedy tokens and
independent PyTorch/full-generation accuracy are not validated. Numerical checks
precede timing. Faer first-use dispatch and validation clocks are not separately
isolated; group construction/load/copy clocks are reported explicitly.

Raw results can be rechecked without weights or cloud:
`python benchmarks/distributive_analysis.py docs/benchmarks/distributive-catalog-real-results.json docs/benchmarks/reuse-audit-real-results.json`.
Three analysis unit tests retain numerical failures and reject missing windows,
wrong paired order/iteration counts, altered tolerance/catalog and invalid clocks.

## Cloud preparation and cleanup costs

Only953851bytes of code/scripts uploaded by the operator; all13841125350bytes
of pinned checkpoint sources downloaded and SHA-verified inside cloud. Nonoverlapping
operator phases:role1.349005s, preflight24.101478s, stack creation196.067701s,
remote-command service readiness171.677044s, code staging26.677331s, cloud download98.109763s,
benchmark job/result collection171.492095s, collection-to-delete1.477839s.
Inside the job, object storage source receipt69.358481s, verified conversion12.184453s and
benchmark subprocess wrapper81.685808s are nested intervals, not additions to
operator wall. They are not pure network/SSD bandwidth or complete generation.

The supervisor retrieved results and requested deletion, then exited1 after
its fixed SDK credentials expired during read-only deletion polling. The original
failure remains recorded. After confirming supervisor termination, fresh CLI
credentials verified the same stack resource name/tags and completed only owned cleanup,
without another paid test. Deletion request to interruption206.592388s;
interruption to verified cleanup222.327932s, including operator recovery time.
All stack components,0active owned instances and0volumes verified deleted at
08:40:19UTC; temporary role deletion verified08:40:23UTC. Original power guard
was released when the failed supervisor exited. Private operator credentials now
refresh from CLI before expiry; this was tested offline, not via a paid rerun.

cloud event lifetimes (include resource creation/deletion):node521.776s,
remote-command service endpoint835.098s, messaging endpoint836.550s. Prospective cumulative reserve
EUR13.17includes this campaign, tax/FX margins and retained historical uncertainty,
without deducting credits, against EUR15. It is not a bill. Final available
account-level UsageUSD3.7127312490 matched Credit-3.7127312488; posting is
provisional, and neither the total nor its delta isolates this campaign's charge.

Decision: retain faer as the optimized option for these expert shapes. Ordinary
reference defaults remain unchanged. Do not add this grouped prototype to runtime
selection or full generation. Further optimization must improve implementation
and demonstrate real speed/accuracy; fewer multiplications alone are insufficient.

## Reproducible method and initial controls

[Authored validation and local clocks](distributive-catalog-validation.json):
three cases on Windows and WSL,12expert cases/240timing windows in total,
all numerical checks pass; limits and checksum failures are rejected. Nine
example tests include seven existing helper tests and two new guards/checks.
313workspace tests pass in series; the initial concurrent run timed out in an
existing peer refresh test and is retained. Final default/combined-feature
Clippy and83offline cloud-kit tests pass. These local controls do not establish
performance on a pretrained model.

```sh
cargo build --release -p mesh-model --features faer-cpu --example catalog-distributive-bench --locked
target/release/examples/catalog-distributive-bench AUTHORED_CATALOG_DIRECTORY 2
```

Use `.exe` on Windows. Explicit expert limit1..16, ascending materialized IDs.
Authored catalogs can run locally. Pretrained catalogs require Linux, the dedicated
cloud-lab environment/bootstrap marker and explicit `--cloud-lab`. No downloads or
file writes in Rust. Existing trusted `mesh-gated-catalog-v1` layout required;
checksums, catalog identity snapshot and all selected tensor shapes are verified.

Both methods use the same decoded f32 weights, one numerical thread and complete
SwiGLU expert operations. Faer is0.24.4; distributive execution reuses the existing
PERF-074 exact scalar group kernel without changing its arithmetic. No additional
quantization: each row groups equal coefficient **bits**, preserving input-column
order within each group and first-occurrence group order. Hash table iteration
never sets accumulation order. Grouping can reassociate sums and change output.

Eight deterministic synthetic input vectors, with varied scales/shifts, are
checked against the same native expert's Rust scalar reference, and against each
other: fixed1e-5absolute+2e-4relative tolerance. These are not real Transformer
activations or an independent PyTorch/full-generation oracle. Numerical failures
remain explicit; they do not relax tolerance or silently select another method.

After separate warmups, five rounds alternate ABBA/BAAB order, two windows per
method per round,16calls per window cycling the same eight vectors. Both decoded
and grouped representations remain resident. Timed calls include allocation and
full expert computation; source read/SHA/decode, builder weight copy, group
construction and numerical checks are outside those windows and reported apart.
Cache state, CPU scheduling/power and load are uncontrolled. Peak RSS is measured
externally for the single benchmark subprocess in Linux cloud execution; logical
representation payloads alone are not an RSS bound.

Limits:64MiB source file,32MiB decoded expert, input/hidden each<=2048,
96MiB worst-case logical group-payload admission. The builder briefly copies
decoded weights; that copy is dropped before timing. Router/metadata, scratch,
output and allocator costs are additional. Exact group indices can make the
representation larger than dense f32 despite reducing multiplication count.

Reproduce authored controls with a trusted built binary:
`python benchmarks/check-distributive-bench.py --binary BINARY --output NEW_DIRECTORY`.
The Python harness creates only a new directory, keeps fixtures/results, checks
unchanged source files, all120windows, F32/BF16 positive and no-scalar-repeat
controls, expert limits and corrupted checksum rejection. Omit either command
to disable; remove only your owned fixture directory afterward. No Python runtime
dependency is added to Mesh-MoE inference.

Cloud kit option `campaign_kind:"expert-benchmark"` is an explicit single-node
diagnostic mode, distinct from the read-only census. It requires verified full
checkpoint sources and64GiB root with unchanged resource/TTL/budget guards.
It cannot enter generic inference staging/campaign commands. The selected
16-expert catalog remains the fixed nonrandom OLMoE subset from PERF-078.
No full generation, routing-quality, distributed or multi-user result follows.
An operator must reconcile cumulative spending before any paid action; the
existing EUR15 ceiling is not reset and credits are not deducted from the reserve.
