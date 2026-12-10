# BF16 catalog/cache integration: authored file-backed MoE

2026-10-29; [contracts](../architecture/bf16-catalog-cache.md),
[ADR0059](../adr/0059-shared-typed-catalog-cache.md), PERF-082.
Explicit BF16 catalog calls share the same typed LRU budget with existing F32
calls. Normal CLI, peer and generation defaults stay unchanged.

## Evidence and reproduction

[Validation/provenance](catalog-bf16-validation.json), unmodified
[first](catalog-bf16-windows-1.json) and [second](catalog-bf16-windows-2.json)
sweeps. Timed source commit72d52ca, with normalized source fingerprints checked
against Git. A later feature-off-only destructuring syntax correction fixes
default Clippy; timed BF16-enabled behavior is unchanged. The initial inferred
i32 generator seed failed release compilation on shifts by32/40; explicit u64
fixed it before any measurement. Failed checks are retained in metadata.

Windows build26300/i7-1355U,12MiB LLC/~32GiB RAM, Rust1.98.1, faer0.24.4,
portable release build with runtime AVX2/FMA selection. Launcher/child use
logical CPU0 affinity, restored on exit. Frequency, thermals, background work
and P/E-core classification are uncontrolled. No hardware counters, network,
VM, hosted Actions, cloud campaign or pretrained weights.

```text
cargo build --release -p mesh-model --features bf16-cpu,faer-cpu --example catalog-bf16-bench --locked
```

Run the executable with one new directory, for example
`target/release/examples/catalog-bf16-bench NEW_DIRECTORY` (Windows adds `.exe`).
The tool rejects existing directories and retains the authored files; no
recursive cleanup or arbitrary checkpoint loading. Dimensions128/64 and1024/512,
two different BF16 experts per catalog, F32 router, top-k2/full softmax. The small
bank deliberately selects both experts to expose capacity boundaries; it is
not large-bank sparsity or decentralized scaling evidence.

Each shape is tested with one/two F32-expert-sized cache budgets and both fixed
faer F32 and BF16 Auto policies. Three rounds reverse method order. Fresh catalog
per record, four requests per record, four deterministic input vectors per shape.
Gold outputs use the existing serial F32 Rust reference outside measured calls
and are reused across policies/budgets/rounds, not independently rerun oracles.
Per sweep24records/96MoE requests/192expert invocations; two sweeps total192MoE
requests/384expert invocations. Numerical checks retain `1e-5+2e-4*abs(reference)`.

Measured request time includes routing, cache access, verified expert loads when
required, execution/output allocation and weighted aggregation. Catalog/router
opening, fixture creation, gold preparation and output comparison are excluded.
The first call is decoded-cache cold; later calls may still miss if LRU churns.
Newly generated/gold-read files are already influenced by the OS page cache;
these are **not cold SSD-device** measurements. Fixture-generation clocks repeat
in each record of a shape and must not be summed as independent work. Source/
SHA/structure/import phases nest inside cache-access; do not double-count them.

## Measured results

For1024/512, one F32 expert owns6,291,456coefficient bytes; BF16 owns3,145,728.
At the same6,291,456byte cache limit, F32 retains one expert and BF16 retains
both. Across four two-expert requests, each record ends with:

| Policy | Verified loads | Hits | Evictions | Peak resident weight bytes |
|---|---:|---:|---:|---:|
| F32 faer, one-slot budget | 8 | 0 | 7 | 6,291,456 |
| BF16, same budget | 2 | 6 | 0 | 6,291,456 |
| F32 faer, double budget | 2 | 6 | 0 | 12,582,912 |
| BF16, double budget | 2 | 6 | 0 | 6,291,456 |

Representative medians across the three rounds (three first-call observations,
nine later-call observations per row), milliseconds per complete local MoE call:

| Case | First sweep later | Second sweep later |
|---|---:|---:|
| F32 faer, one-slot budget | 10.7502 | 10.3621 |
| BF16, same budget | 0.2945 | 0.2482 |
| F32 faer, double budget | 0.4020 | 0.4250 |
| BF16, double budget | 0.2353 | 0.2206 |

When both fit, observed later-call ratio is1.71–1.93times faer. The much larger
equal-budget gap at the capacity boundary comes from avoided source reads,
hashing and materialization as well as the different compute/storage path;
it is not a35–42times numerical-kernel speedup. First-call1024/512 medians are
7.34–10.19ms depending on method/budget/run, and include both verified loads.
The tiny128/64 resident case has little stable advantage and can regress
(first sweep0.0061ms BF16 versus0.0056ms faer); do not generalize improvements.
Sampling/host noise prevents a universal latency claim or p99 conclusion.

Both sweeps pass all fixed output checks, maximum normalized error0.001289
(limit1). They use well-conditioned authored inputs; earlier PERF-081 outlier/
serial-parity failures remain unresolved and retained. No full Transformer,
real checkpoint, tokens-per-second or remote inference result is added.

## Resource and robustness checks

Eight new library tests cover mixed-format shared budget, separate representation/
digest/selection keys, Auto/Portable reuse, LRU capacity, sparse output equality,
pre-I/O rejection, invalid input/ID nonmutation, corrupted-source reload and
recovery, original-dtype/shape failures, actual payload checks, profiling and
adaptive F32 isolation.344combined-feature workspace tests and default model
tests pass. Default/combined all-target Clippy, build and formatting pass after
the documented feature-off compatibility fix. Three offline evidence tests
verify expected per-call LRU/load/phase counters, ordering and preserved errors.

Cache weight accounting excludes routers, source buffers, loader/compute scratch,
metadata, allocator overhead and process RSS. Both representations, if retained,
are counted; the limit is per catalog, not all catalog instances. The same
model identity is preserved, but independently keyed snapshots cannot alias.
Warm snapshots do not reread files; reloads authenticate again. No new unsafe
integration code or dependency. Benchmark fixtures are retained only locally.

Offline validation (does not re-execute numerical outputs):

```text
python benchmarks/catalog_bf16_analysis.py docs/benchmarks/catalog-bf16-windows-1.json
python -m unittest discover -s benchmarks -p test_catalog_bf16_analysis.py -v
```

Next integration gate: explicitly connect typed BF16 providers to full model
sessions and compare against independent real-model outputs before enabling
remote generation or changing any default. New paid tests require a separate
current budget review; none were launched here.
