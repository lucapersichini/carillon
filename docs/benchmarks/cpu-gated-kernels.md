# Opt-in f32 SwiGLU CPU kernel comparison

The real-model gated expert currently defaults to ordered reference f32 dot
products. This experiment reuses the existing pinned matrixmultiply 0.3.10
adapter for gate/up/down projections, with the same SwiGLU activation and sorted
model aggregation. Synthetic ReLU MatrixBackend already used this dependency;
there is no new numerical dependency or hand-written SIMD kernel.

## Activation and defaults

`GatedExpert::execute` remains reference. Library callers can explicitly use
`execute_with_kernel(input, budget, GatedKernel::MatrixMultiply)`; select
`GatedKernel::Reference` or the original method to disable. This is f32-only,
not a quantized backend. Vector workspace bounds exclude matrixmultiply internal
packing, source buffers, weights, allocator overhead and RSS. Default routing,
attention, normalization, head and all peer/storage execution remain unchanged.

The existing development example gains one optional positional argument:

```sh
cargo build -p mesh-model --example cpu-kernel-bench --example compare-generation --features text-tokenizer --release --locked
cargo run -p mesh-model --example compare-generation --features text-tokenizer --release --locked -- GENERATION_DIRECTORY matrix
```

Omit `matrix` or pass `reference` for the default. Other values are rejected.
This affects expert FFNs only, not all Transformer operations or ordinary CLI.
The fixed two-prediction oracle/rollback trace and existing numerical tolerances
are retained. No remote dispatch is enabled by this option.

```powershell
./benchmarks/cpu-gated-kernels.ps1 -Source GENERATION_DIRECTORY -Output .local-lab/NEW_RUN
```

PowerShell7 and both prebuilt release examples, existing verified generation
fixtures and enough host RAM for the default dense model/cache are required.
Default Rounds6/Iterations5, bounds1..20/1..100, may be set with `-Rounds` and
`-Iterations`. `-SkipGeneration` explicitly omits the model-level ABBA check;
it still requires fixtures for three pretrained experts. Disable the experiment
by not invoking it; no global flag/environment change persists. Output must be
new and ignored; identities/VMs/cloud/network/firewall/drivers are not created.
Only owned child process handles are killed on failure/deadline (600s per child).
Private files remain for review/reuse. No model is downloaded by this harness.

## Method

Hot cases: synthetic128/256,512/1024,2048/1024 and4096/4096 input/hidden,
plus one verified24MiB decoded pretrained OLMoE expert each from layers0,8,15.
Pretrained weights use deterministic synthetic activations here; actual routed
activations are covered separately by full-generation checks. Expert source
read/hash/BF16 conversion and synthetic initialization are reported outside hot
timing. Each case checks reference/matrix outputs at1e-5+2e-4*abs(reference),
then runs ABBA/BAAB alternating rounds with equal repetitions and untimed numeric
rechecks. Hot windows include vector allocation, library packing, projections
and SwiGLU; they are not isolated FMA instruction timings. First-call timings
have fixed reference-then-matrix order and are not a matched cold comparison.

Model-level windows use reference/matrix/matrix/reference in independent native
processes, same fixture and default840MiB/35-entry local decoded cache. Full16
layers,50,304logits, two greedy predictions and deliberate failed-append replay
use the existing oracle/tolerances. Preparation is read/hash/conversion combined;
FFN compute is separate. Dense/reference operations are unchanged. OS caches
are not flushed; no compilation runs concurrently with timing. Host frequency,
thermal state, core placement/background remain uncontrolled. RSS is sampled at
about100ms per process and is not a guaranteed peak or a per-kernel packing bound.

The example reports runtime/OS-enabled AVX,AVX2,FMA and AVX512F flags on x86-64.
AMX CPUID bits are CPU capability bits only, not OS enablement or execution.
No AVX512 or AMX backend is implemented/tested here. The pinned library's
`src/sgemm_kernel.rs::detect` selects FMA+AVX2 when those detected flags are true,
otherwise FMA/AVX/SSE2/fallback (NEON on supported AArch64). This is source-based
dispatch attribution, not a hardware instruction trace. `std` runtime detection
is enabled, optional library threading is not. No target-cpu=native recompilation
or forcing unsupported ISA is required. Any observed difference also includes
packing and arithmetic ordering; it cannot be attributed solely to SIMD width.

Results and failed attempts are indexed only in PERF-069. Matrix execution stays
opt-in regardless of microbenchmark outcome; production adoption requires model
correctness and relevant end-to-end benefit, including memory/packing costs.

## Executed results

Windows 11 build 26300, Intel Core i7-1355U,34,029,125,632bytes RAM, local NVMe,
Rust 1.98.1, matrixmultiply0.3.10/std, no external RUSTFLAGS. Runtime AVX/AVX2/FMA
are true; AVX512F and AMX tile/BF16/INT8 CPU bits are false. Thus no AVX512/AMX
performance test was possible on this host. ISA dispatch is attributed from the
pinned source; the experiment did not trace hardware instruction execution.

Six alternating rounds,12 windows per kernel/case, five timed expert calls per
window:168windows/840timed calls total. Median ms per resident expert:

|Case|Reference ms|Matrix ms|Observed matrix median change|
|---|---|---|---|
|synthetic-small|0.0326|0.0664|+103.4%|
|synthetic-medium|0.7347|0.6613|-10.0%|
|synthetic-real-shape|3.2900|2.9416|-10.6%|
|synthetic-large|38.2863|30.0687|-21.5%|
|pretrained-layer-0-expert-0|7.7359|7.3819|-4.6%|
|pretrained-layer-8-expert-1|7.4951|8.3043|+10.8%|
|pretrained-layer-15-expert-7|6.8490|6.7198|-1.9%|

Positive means slower. These synthetic/pretrained results are mixed; real
weights use synthetic activation vectors for this table. Different cases run in
fixed order and have different values/cache/thermal conditions: do not infer a
weight-format effect by comparing equal-shape cases. Within each case kernels
alternate in balanced order. All case outputs pass1e-5+2e-4*abs(reference);
maximum absolute error across the seven cases is1.0803342e-7. The complete hot
process takes10.736148s and sampled peak working set206,184,448bytes; allocation/
packing memory is not isolated by kernel.

Full-model ABBA process walls: reference20.737210s, matrix24.389080s,
matrix24.117116s, reference24.770431s. Means22.753821/24.253098s, an observed
6.59% longer matrix wall in this small campaign. Reference variation shows why
this is not a definitive causal regression or a general CPU/ISA conclusion.
Accepted-step expert compute means2.326991/2.556637s and preparation means
10.238523/11.022380s. These exclude deliberately rejected work: provider stats
are reset before the accepted retry. Whole-process walls include initialization,
failed-append/replay and reporting; cumulative cache counters include384calls
per process, including128deliberately rejected-step calls. Do not add nested
wall/provider/head timings or treat preparation as pure SSD latency.

All eight accepted predictions pass16-layer hidden/full50,304-logit/greedy
checks; trajectory510,806,2181. Four injected head-budget failures preserve K/V
positions and successful retry. Maximum observed logit error8.6784363e-5 remains
within the original elementwise1e-4+2e-4*abs(reference) tolerance; none widened.
Default840MiB/35-entry cache has0hits/384misses/349evictions in every process.
Sampled generation peak working set is about2.411GB in both modes; no per-kernel
packing bound follows. No model download or remote-machine test occurred.

Decision: retain reference defaults, keep matrix opt-in for reproducible
experiments. This SGEMM adapter performs batch-one projections; packing/reduction
strategy may explain some results, but those costs were not separately profiled.
A mature GEMV-specific adapter or batching could behave differently. Faster
arithmetic alone does not remove observed read/hash/conversion costs.

[Every numerical window and native artifact/source hashes](cpu-gated-kernels-results.json)
is allowlisted by `benchmarks/summarize-cpu-gated.py RAW_SUMMARY --output SAFE_JSON`.
The exporter requires a completed Windows x86-64 campaign with full-model ABBA;
`-SkipGeneration` output is deliberately insufficient for this published gate.
Three offline tests cover balanced counts/order, unchanged tolerance/greedy/K/V,
cache bounds, finite timings and private-metadata omission. It validates reports,
not tensors independently; native execution already checks the numerical oracle.
The measured source is50efae0; the later scoped dead-code annotation only restores
Clippy compatibility when the generation source is imported by grouped peers.
No arithmetic, timing path or default changed in that annotation.

The reused dependency is MIT OR Apache-2.0, pinned with its checksum in Cargo.lock;
no new numerical library or copied third-party kernel is introduced.
