# Authored lossless storage and operation-reuse experiment

This optional Rust example evaluates distinct mechanisms using identical authored
BF16 coefficients, f32 inputs and complete SwiGLU experts. It accepts no model
paths, performs no downloads/network requests and changes no runtime defaults.
It does not quantize an existing checkpoint. No pretrained weights are used.

## Methods

| Method | Representation and computation |
|---|---|
| `faer` | Existing sequential faer 0.24.4 over f32 weights widened exactly from BF16 |
| `dense-f32-control` | Borrowed dense f32 rows; scalar first pass, then explicit AVX2/FMA with four vector accumulators |
| `bf16-inline` | Original BF16 words widened at each load; same reduction as the dense control |
| `exponent-packed` | Exact sign/fraction byte plus packed four-bit exponent code; 15 dictionary entries and escape. Decode one row into f32 scratch, then the same reduction |
| `column-products` | Position-scoped dictionary of exact BF16 coefficients; compute each distinct `w*x_j` once across concatenated gate/up rows; down has an independent plan |
| `shared-pairs` | Position-scoped dictionary of two-coefficient tuples; compute shared partial sums once. Equal coefficients also factor `w*(x_j+x_(j+1))` |

Product/pair codes are one byte when at most 256 entries are needed per position,
otherwise two. Offsets, dictionaries, exponent escape positions/values and
row-offset arrays are included in logical payload. No implicit fallback hides
a regression. The product/pair plans are separate prototypes, not the earlier
row-wise scalar grouping or the catalog's adaptive block selector.

## Reproduction

Windows PowerShell, at the repository root:

```powershell
$env:CARGO_BUILD_JOBS = '2'
$env:CARGO_INCREMENTAL = '0'
$env:RUSTFLAGS = '-C target-cpu=native'
cargo test --release -p mesh-model --features faer-cpu --example lossless-reuse-bench --locked
cargo build --release -p mesh-model --features faer-cpu --example lossless-reuse-bench --locked
.\target\release\examples\lossless-reuse-bench.exe > results.json
```

Linux uses the same Cargo commands and
`./target/release/examples/lossless-reuse-bench`. The native-target build must
run on the build CPU; do not distribute it as a portable runtime artifact.
`--smoke` uses only the smallest authored fixtures, not the full sweep. Other
arguments are rejected. Disable by not invoking; feature and example are absent
from normal CLI execution. No additional dependency or driver; the refined
benchmark's narrowly scoped unsafe SIMD operations are described below.

For the recorded Windows affinity/deadline/memory observations, after building:

```powershell
.\benchmarks\test-lossless-reuse.ps1 -OutputDirectory .local-lab/new-lossless-run
```

The directory must not already exist. Optional `-Smoke` validates the small
fixtures; `-TimeoutSeconds` defaults to180 (range1–600). Only the owned launcher
and child use logical CPU0 affinity, restored on exit; P/E-core classification,
frequency and other host activity are not controlled. The harness uses a hidden
child window, polls the process peak working set every250ms and verifies the
binary/source fingerprint. The largest observed peak is not a per-method RSS
comparison or guaranteed final process peak. Failed numerical checks return an
error after retaining the complete report. No host configuration is changed.

## Workloads and numerical contract

Fixed seed 42; dimensions `(input,hidden)` of `(128,64)`, `(512,256)` and
`(2048,1024)`. Four authored patterns: four-valued coefficients; broader BF16
with rare exponent outliers; deliberately repeated coefficient pairs; and a
control with unique weights per column across gate/up, with no product/pair
arithmetic reuse. These distributions are controls, not measured OLMoE histograms.

There are twelve single-expert cases and two largest-shape cases rotating four
experts (`broad-bf16`, `shared-pairs`). Rotation exceeds this test host's LLC for
dense f32 payload. It does not measure DRAM bandwidth, flush caches or guarantee
every read comes from DRAM. "Resident" means no weight-file I/O; a single large
expert may itself exceed cache. All representations remain co-resident.

Four deterministic f32 vectors per expert. Every method is compared with the
existing f32 reference, faer, and a separate wider-precision f64 SwiGLU path.
The f64 path is not exact real arithmetic or an official model oracle.
Tolerance remains `1e-5 + 2e-4*abs(reference)`. Exponent-packed output must also
match the dense control bit for bit. Raw failed checks remain in JSON and make
the process exit nonzero; timings are still retained.

Unit tests round-trip all 65,280 finite BF16 bit patterns, including signed zero
and odd-width rows/escape handling. They reconstruct both byte/word dictionary
plans and test input-position scope and nonfinite/oversized admission. Explicit
FMA and cancellation counterexamples demonstrate that product caching and pair
reassociation do **not** guarantee bit-identical arithmetic or acceptable error
on every possible input. These are experimental candidates, not universally
validated production backends.

## Timing and resources

One warm-up call per method/expert after correctness checks. Five rounds rotate
method order and then reverse it; each method has ten windows, each averaging
four complete calls. Four-expert windows visit all four experts. Reported
medians are medians of window means, not individually measured p99 latencies.
Outputs and necessary scratch allocation are included. Generation, dictionary
construction, dense conversion, correctness and warm-up are outside hot timing.
Setup totals and individual construction phases are recorded separately; nested
phases must not be added again to setup totals.

The fixed sweep admits at most 512 MiB of logical co-resident weight payload.
This is not an RSS limit: allocator capacity, builders, outputs, oracle and
scratch add memory. Row scratch is at most 8 KiB per projection; plan product
scratch is at most 8 KiB per projection. Library scratch/temporaries and result
buffers are additional. Only one case bank is kept at a time. No thread pool
is introduced. The refined version detects AVX2 and FMA before using explicit
vector dot products, nibble/exponent decoding and indexed gathers. A scalar
fallback remains. Unsafe pointer operations are confined to the benchmark
support module: slice lengths bound loads/stores; immutable private plan
construction proves gather indices valid. Tests cover unaligned input, scalar
tails, both index widths and exhaustive finite coefficient decoding. There is
no unchecked remote/checkpoint input to these helpers. Physical cache traffic
has not been profiled; intrinsic use is not hardware-counter attribution.

Results and admission decision are recorded under PERF-080 in the
[single performance index](performance-index.md). This experiment makes no
real-model, full-generation, distributed or tokens-per-second claim.

## Executed Windows results (2026-10-29)

Intel Core i7-1355U, 10 cores/12 logical processors, 12 MiB LLC, approximately
32 GiB installed RAM; Windows build26300, Rust1.98.1, faer0.24.4. All methods are
single-threaded, pinned to logical CPU0 by the launcher. Two SIMD sweeps follow
an initial scalar sweep. CPU frequency, thermals, background load and P/E-core
classification are uncontrolled; no confidence interval or hardware-counter
attribution is available. These are exploratory measurements.

Provenance, process observations and checks:
[validation JSON](lossless-reuse-validation.json).
Unmodified raw records:
[scalar](lossless-reuse-windows-scalar.json),
[first SIMD](lossless-reuse-windows-simd-initial.json),
[SIMD repeat](lossless-reuse-windows-simd-repeat.json).
Source commits are recorded for each variant, and all embedded source
fingerprints were checked against those Git revisions. The repeat changes only
storage-parity reporting/tests, not the timed SIMD kernels.

The initial scalar implementations never beat faer. Explicit SIMD substantially
changes the comparison, demonstrating why the scalar prototype alone cannot
settle the general idea. Representative repeated-sweep large-shape medians, in
milliseconds per complete expert call:

| Authored case | Bank | faer f32 | BF16 inline | Exponent packed | Shared pairs |
|---|---:|---:|---:|---:|---:|
| Four-valued | 1 | 1.2935 | 0.6831 | 1.0696 | 0.7412 |
| Repeated pairs | 1 | 1.1772 | 0.6381 | 1.0492 | 0.7336 |
| Unique per column | 1 | 1.7282 | 0.9316 | 1.8211 | 7.4976 |
| Repeated pairs | 4 | 1.2854 | 0.9043 | 1.3251 | 0.8343 |

All checks pass for these four cases. Across both SIMD sweeps, eligible large
cases show BF16 inline1.42–1.89times faster than faer. This combines a different
kernel with preserving the original16-bit storage rather than expanding all
weights to32bits. It is **not** an equality-based operation-dedup speedup. The
dense SIMD control is also reported, so improvements need not be attributed
solely to compression or compared only with an inferior scalar implementation.

For a large representative expert, payloads are25,165,824bytes dense f32,
12,582,912bytes BF16, and9,453,625..9,544,882bytes exponent packed. The latter
saves an additional24.1–24.9% relative to BF16, including recorded metadata and
escapes, but remains slower than BF16 inline throughout these sweeps. It is a
capacity candidate, not an adopted compute optimization. Overall process peaks
observed by polling are approximately336–337MiB with all representations and
builders, not separate per-method memory consumption.

Construction is not free: the repeated-pair large case in the SIMD repeat
spends135.84ms building the column plan,68.11ms building the pair plan and37.46ms
encoding exponents, versus sub-millisecond hot calls. Dense conversion costs
14.54ms and the shared gate/up builder copy4.40ms. These are nested setup phases,
not additional hot latency; reuse plans need sufficient lifetime to amortize them.

Shared-pair plans beat faer on deliberately highly repeated large fixtures,
but do not consistently beat the stronger BF16 baseline. In the repeated-pair
single-expert case, the first SIMD sweep has0.6658ms pairs versus0.7239ms BF16;
the repeat reverses that comparison:0.7336ms versus0.6381ms. The four-expert
case is modestly favorable to pairs in both sweeps, but is exploratory, with
uncontrolled host conditions. On unique-column data, pairs regress heavily.
The favorable fixture eliminates99.7% of counted projection multiplications;
this excludes additions, lookup/conversion work and SwiGLU arithmetic. Fewer
multiplies do not imply the same reduction in total execution time. No measured
OLMoE activation/weight distribution is represented by this constructed case.

### Numerical failures are retained

All three full sweeps exit1. Each has12eligible cases and2ineligible large
`broad-bf16` cases, including the four-expert rotation. Failed method/vector
checks number43/46/46 out of480 per sweep. No threshold, seed or fixture was
changed to remove failures. Ordinary unit-test success does not make the full
numerical sweep pass.

In the SIMD repeat, faer and both SIMD storage controls remain within the f64
threshold, but disagree with the older serial f32 reference on some high-dynamic-
range/cancellation inputs. Column-products match that serial path yet violate
the f64 threshold in some checks; shared pairs also have f64 violations. Thus
these cases diagnose reference/reduction sensitivity as well as reuse risk;
they do not establish that exact coefficient decoding corrupted the model.
All160explicit storage-output bit-parity checks in the repeat pass against the
corresponding dense SIMD control. This distinction is preserved in raw data.

### Decision and verification

Do not promote a backend or change defaults. Prioritize a separate BF16-backed
storage/compute adapter for later matched real-model validation; keep packed
exponents and arithmetic reuse as independent research candidates. A real audit
must establish pair structure before investing in a general shared-DAG kernel.
All real-weight work remains cloud-only and separately budgeted; none ran here.

Executed:11native release example tests,3evidence-validator tests,313default
workspace tests, formatting, workspace compilation and Clippy, plus faer
all-target Clippy. The smoke launcher passes and verifies source/binary pairing.
Three full sweeps provide2,520windows and10,080timed calls; their numerical
failure status is separate from these software checks. The first native release
build took146.996s; raw sweep walls16.245/8.547/10.971s (exact values in validation
JSON). Setup/build and hot clocks are distinct; dictionary construction can
dominate short-lived use. No hosted Actions or cloud resources were used.

Offline evidence checking:

```text
python benchmarks/lossless_reuse_analysis.py docs/benchmarks/lossless-reuse-windows-simd-repeat.json
python -m unittest discover -s benchmarks -p test_lossless_reuse_analysis.py -v
```

The checker validates coverage, ordered windows, medians, payload formulas and
preserved failures; it does not independently re-execute floating-point outputs.
