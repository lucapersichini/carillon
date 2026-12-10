# PERF-083: default Auto provider in complete authored generation

Scope: local CPU, synthetic original-BF16 expert weights, complete authored
Transformer generation. Not a pretrained model or distributed/cloud run.
The [default contract](../architecture/automatic-catalog-generation.md) and
[ADR0060](../adr/0060-default-auto-managed-generation.md) limit rollout to the
new managed local catalog API. Historical drivers retain explicit policies.

## Fixed work and correctness

Two layers, eight experts per layer, top-2, four prompt IDs, four greedy steps.
Shapes: input/hidden 128/256 with vocabulary 512, and 512/1024 with vocabulary
8192. Expert values are authored directly as BF16 patterns; they are not rounded
from an existing F32 checkpoint. Dense weights are authored F32. All compared
modes explicitly use faer for attention/output head; only provider expert policy
differs: F32 faer, original BF16 Auto kernel, default Auto provider.

An existing serial Rust reference produces gold logits/routes/tokens, separately
from the provider modes. Every captured logit passes unchanged
`1e-5 + 2e-4*abs(reference)` tolerance. All four greedy IDs and selected routes
match exactly. Maximum absolute error is 5.365e-7 for the small case and 1.371e-6
for the large case across all modes/sweeps. Each shape has one four-step gold
reused by its comparisons, not hundreds of independent reference evaluations.
This is neither independent PyTorch nor semantic-quality validation. Earlier
PERF-081 adversarial full-SwiGLU reference mismatches remain; this test does not
erase or repair them.

The timed fixture invokes complete `GreedyModel::generate` through
`CatalogProvider::execute_group`. A separate example unit test compares the new
`generate_catalog` wrapper against the callback path on all logits/tokens and
checks topology failure before cache loading. Provider unit tests cover bounds,
mapping, output budgets, dtype/default selection and explicit policies.

## All observed medians

Milliseconds per complete four-step generation, median of ten two-generation
windows per mode. All processes pinned to affinity mask 1, runtime dispatch,
no native-CPU compiler flags. Windows, i7-1355U, Rust 1.98.1, faer 0.24.4.

| Sweep | Input | F32 faer | Forced BF16 | Auto | faer / Auto |
|---|---:|---:|---:|---:|---:|
| Preliminary 1 | 128 | 1.6281 | 1.4491 | 1.5985 | 1.019 |
| Preliminary 2 | 128 | 1.4077 | 1.2894 | 1.3977 | 1.007 |
| Final 1 | 128 | 5.7979 | 9.5691 | 11.0613 | 0.524 |
| Final 2 | 128 | 3.9191 | 4.2751 | 5.1246 | 0.765 |
| Preliminary 1 | 512 | 17.7854 | 15.1155 | 15.0494 | 1.182 |
| Preliminary 2 | 512 | 18.2465 | 15.0678 | 15.2321 | 1.198 |
| Final 1 | 512 | 96.7681 | 86.3710 | 89.1140 | 1.086 |
| Final 2 | 512 | 70.6600 | 33.3703 | 50.3816 | 1.403 |

Auto selects F32 faer at input 128 and original BF16 at input 512. The large
case is favorable in all four sweeps, but the host became highly variable.
Even the small same-backend control regresses in later sweeps. Background load,
frequency and thermal conditions were not instrumented; these data do not
prove a cause, uniform nonregression, a stable 18–20% benefit or a universal
speedup. Preserve all runs rather than selecting favorable observations.

## Timing and memory boundaries

Five rounds rotate three modes, then mirror their order. Two generations per
window; 120 timed generations per sweep, 480 across four sweeps. Correctness
passes warm caches before timing. Each timed generation still checks the gold
selected work and greedy outputs, without storing logits. Session/KV creation,
prefill, four predictions, greedy feedback, dispatch and warm cache lookups are
inside the generation clock. Authored fixture construction, file writing,
catalog opening, initial correctness/loads and policy setup are outside it.
Raw `wall_seconds` and supervisor process clocks include broader work and are
separate, not additive phases. No cold-SSD or network conclusion.

All three policies use equal budgets sufficient for 16 F32 experts. Per policy
and case: 21 generations including correctness, 588 cache lookups. Small case
loads 12 unique experts, hits 576; large loads 8, hits 580; no evictions.
Resident F32/BF16 payload: small 4,718,592/2,359,296 bytes; large
50,331,648/25,165,824 bytes. Auto keeps F32 in the small case and BF16 in the
large case. These are cache payloads, not process RAM: authored F32 gold banks,
dense weights, source/router data, allocator, outputs and workspace also exist.

## Reproduction, provenance and verification

```powershell
cargo build --release -p mesh-model --features faer-cpu --example generation-bf16-bench --locked
# Pin the process to one logical CPU for comparison; use a NEW directory.
target/release/examples/generation-bf16-bench.exe NEW_DIRECTORY
python -m unittest discover -s benchmarks -p test_generation_bf16_analysis.py
```

The binary requires a new path, writes/retains authored files and never deletes
existing paths or accepts a pretrained checkpoint. Four raw JSONs and
[validation/provenance](generation-bf16-validation.json) record source SHA,
reconstruction, hardware, private-supervisor clocks, payload accounting and
local check exits. Preliminary runs precede the appended unit module/default
feature promotion; their hash is reconstructed from the pinned source before
`#[cfg(test)]`. Non-test timed code is unchanged. Final runs hash full pinned
source. Feature metadata and all numerical controls remain disclosed.

Executed locally: formatting/build, workspace tests with faer (346 passing),
workspace Clippy, combined feature Clippy, no-default mesh-model tests (56),
new generation example test (1), existing faer fixture test (1), evidence
analysis tests (3) and offline infrastructure tests (83). The first offline
Python attempt hit 43 sandbox TEMP permission errors; rerun with workspace
TEMP/TMP passed. No cloud, VM or hosted CI run. Existing CI steps gain offline
evidence/example coverage for a future authorized run, without a new job.

Build took 184.899s; workspace test process 221.756s, each independent wall
clock. Other check clocks and process walls are in the validation JSON. These
costs are retained for the performance ledger, not inference phase attribution.
