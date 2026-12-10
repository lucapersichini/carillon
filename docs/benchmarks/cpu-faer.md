# Sequential faer CPU backend: expert and dense ablation

2026-10-28, R2 third synthetic increment, indexed under PERF-072. Same complete
resident synthetic decoder, weights, input and one-thread allowance. Change
only the numerical backend in experts and/or dense Q/K/V/O + vocabulary head.
No pretrained model, network, VM or cloud resource is used. This is not the
previous local worker-count experiment.

## Backend and scope

Optional `faer-cpu` enables faer 0.24.4 (MIT), defaults disabled and only `std`
selected. Every call explicitly uses `Par::Seq`, even in a build that also
contains Rayon. Safe row-major borrowed slice views and transpose views use
existing f32 buffers without copying/repacking the entire weight bank. No new
unsafe code or native C/C++ installation is introduced. Upstream matmul has
row/column-major matvec branches for single-row/single-column output and GEMM
for the prefill batch; source inspection establishes those branches, not a
profile of which CPU instructions ran. See [research](../research/inference-backends.md)
and [ADR0048](../adr/0048-sequential-faer-cpu-evaluation.md).

Five modes isolate components:

| Mode | Expert projections | Attention Q/K/V/O and head |
| --- | --- | --- |
| reference | Rust ordered reference | Rust ordered reference |
| matrix | matrixmultiply 0.3.10 | matrixmultiply 0.3.10 |
| faer-experts | faer 0.24.4 sequential | reference |
| faer-dense | reference | faer 0.24.4 sequential |
| faer-all | faer 0.24.4 sequential | faer 0.24.4 sequential |

Norm, router, RoPE, attention scores/weighted sums, aggregation and greedy
selection remain unchanged. No threading or quantization is added in this
comparison. Payload admission and finite/shape checks remain active; library
packing/allocator metadata is outside payload budgets, so no hard RSS bound.

## Method and evidence

Same seeded fixture as prior PERF-072 reports: two layers, eight SwiGLU experts
per layer, top-2, hidden 128/256/512, intermediate twice hidden, vocabulary
512/2048/8192, four MHA query/KV heads, Q/K RMSNorm, RoPE, residuals, embeddings
and final norm/head. Prompt IDs [1,7,3,9], four greedy predictions, fresh KV
per request with capacity 7. Shared resident weights across all modes; payloads
7,352,832/31,482,880/142,657,536bytes. Initial ten rounds and repeat twenty rounds,
three requests/window. Rotate all five modes then reverse each next block of
five rounds; every mode occupies every slot equally. Repeat has20 windows and
60 timed requests per mode/case,300 windows overall; initial has150 windows.

Before timing and after each round compare all four vocabulary vectors with
absolute1e-5 + relative2e-4 tolerance, exact tokens and exact routed expert trace.
Every timed request must retain the initial greedy IDs and routed work. Both
campaigns pass without tolerance changes. First maximum absolute discrepancies
across all cases/modes are at most1.371e-6; repeated validations pass too. This
is deterministic synthetic coverage, not an independent pretrained oracle.
Engine tests also cover analytic orientation, odd dimensions, batched views,
MHA/GQA/QK-normalized full-vs-KV behavior, budget/shape/nonfinite and overflow.

Windows x86-64, Intel Core i7-1355U,34,029,125,632bytes RAM, Rust 1.98.1 release,
f32, one numerical thread. No build/test/metadata scan ran concurrently with
benchmark timing. Case order small→medium→large, OS caches/frequency/thermals,
hybrid-core placement and background load uncontrolled. Early outliers prompted
one longer repeat; preserve both. No p95 or significance claim from these counts.

Repeat **median window mean ms per whole four-prediction request**:

| Case | Reference | Matrix | Faer experts | Faer dense | Faer all |
| --- | --- | --- | --- | --- | --- |
| small | 2.138 | 2.361 | 1.205 | 2.319 | 1.370 |
| medium | 16.183 | 18.846 | 8.448 | 12.210 | 6.132 |
| large | 72.223 | 75.290 | 42.612 | 58.760 | 24.864 |

Repeat reference/faer-all median ratios1.56x/2.64x/2.90x; initial ratios
1.65x/2.16x/2.62x. Initial reference/faer-all ms1.705/1.036,9.243/4.279,
59.732/22.803. Small faer-dense regresses in both campaigns; experts-only is
better than all-faer there. Do not apply a universal policy to every shape.
Repeat large ranges reference50.931..117.308ms vs faer-all19.219..37.483ms;
initial reference includes a255.628ms window. Repeat medium ranges
8.579..27.049 vs4.314..12.252ms overlap; absolute clocks vary materially between
runs. These workload-specific medians do not establish the production CPU limit,
a real-model speedup, or that CPU network inference beats an optimized single PC.

Request clocks include KV/scratch allocation, reference checks, all decoder
operations and tiny observers, excluding initial weight construction/kernel
selection/model-view creation. First warm numerical checks precede each timed
round sequence; no cold SSD or checkpoint loading. Repeat weight construction
10.356/17.219/133.362ms, not actual checkpoint load time. Whole runners
20.680s/29.921s include nested setup, validation and reporting, not additive
inference costs. Repeat sampled Windows process lifetime peak working set
151,769,088bytes/private commit151,261,184bytes at100ms; not per-mode peaks,
guaranteed final peaks or hard resource limits. Initial values are retained.

## Reproduce, cost and decision

```powershell
cargo build -p mesh-model --example cpu-faer-bench --release --features faer-cpu --locked
python benchmarks/cpu_faer_baseline.py --binary target/release/examples/cpu-faer-bench.exe --metadata metadata.json --output NEW_RESULTS_DIRECTORY --rounds 20 --iterations 3
```

Use the same strict generic cpu_model/ram_bytes/rust_version metadata as
[the first CPU runner](cpu-decoder-baseline.md); Python is stdlib developer
reporting, not a production dependency. Native `cpu-faer-bench 20 3` exports
JSONL directly; Linux omits `.exe`. Arguments1..20, fresh output directory,
owned-child300s timeout; interruption/error kills only the owned running child.
Non-Windows memory metrics are null. The validator rejects incomplete/debug,
nonfinite, missing/duplicate/reordered windows and missing numerical evidence;
it validates the report, not tensors independently.

[Initial raw](cpu-faer-results/initial-raw.jsonl),
[initial summary](cpu-faer-results/initial-summary.json),
[repeat raw](cpu-faer-results/repeat-raw.jsonl),
[repeat summary](cpu-faer-results/repeat-summary.json). Both record the same
native executable and LF-normalized runtime source fingerprints (working branch
based on2ef331d, honestly dirty). Cargo.lock/toolchain complement source hashes.
Offline evidence tests recompute both recorded campaigns.

Engineering cost is material:40 new locked packages, all with permissive MIT
options according to [recorded crate license metadata](../research/faer-dependencies.json).
Initial engine-feature build/test compilation40.29s; combined model all-targets
Clippy1m35s, tiny example test compilation2m09s, first release compilation3m06s.
These are observed command/build clocks under uncontrolled host load/cache,
not isolated dependency costs or inference timing. Local C: free space fell
from about8.11GB before development to3.06GB during builds and later8.29GB
without project cleanup. Other host writes were not controlled; these values
are not project artifact sizes or an attribution of bytes to faer. A broad
artifact-size scan was interrupted before completion and supplies no size total.
No source, model data or unrelated repository was removed.

Decision: keep this as an explicit mature CPU candidate with reference fallback;
defaults stay unchanged until matched real-checkpoint validation. Synthetic
benefit justifies that next experiment, not extrapolating a2.9x OLMoE speedup.
Storage/cache costs, actual dimensions and parallel dense/expert interactions
must be measured separately. No cloud budget is reset and no paid run is launched.
