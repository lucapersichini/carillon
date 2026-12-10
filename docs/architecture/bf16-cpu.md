# Experimental BF16 CPU adapter

Feature `bf16-cpu` is now enabled by default in mesh-model, forwarding to the
engine. Standalone mesh-engine retains its explicit feature. This
library-only path stores original BF16 coefficients and computes with f32
activations/accumulators. It neither rounds F32 weights to BF16 nor changes
activation precision. Existing `Tensor`, `GatedKernel`, CLI, catalog/cache,
remote execution and historical callback generation defaults are unchanged.
The new [managed catalog generation](automatic-catalog-generation.md) defaults
to Auto within its supported envelope. Subsequent explicit
[BF16 catalog/cache APIs](bf16-catalog-cache.md) share one typed LRU budget.

## Public interface

`mesh_engine::bf16::Bf16Tensor::new(rows,cols,Vec<u16>,payload_budget)` takes
ownership of original finite BF16 words, checks dimensions/overflow and bounds
logical payload. Immutable `bits()`, dimensions and `payload_bytes()` expose
storage without a f32 shadow. `project(input,workspace_budget,kernel)` checks
input dimensions/finiteness before allocating a bounded f32 output and rejects
nonfinite arithmetic.

`Bf16GatedExpert::new(gate,up,down,payload_budget)` checks complete SwiGLU geometry
and aggregate weight payload. `execute(input,workspace_budget,kernel)` preserves
stable sigmoid, checks intermediate/output finiteness and admits the conservative
`(2*hidden+input)*4` vector budget before execution. Weight/source/allocator/input
and fixed-size kernel stack locals are excluded from workspace estimates.
Logical payload bounds are not process RSS limits.

`Bf16Kernel::Auto` selects AVX2/FMA on supported x86-64 CPUs after runtime
detection; otherwise it selects `Portable`. `Portable` can be forced explicitly
on the same CPU. Both use four groups of eight fused accumulators, the same
pairwise group reduction and scalar tail. `name()` reports the selected path.
Portable means portable Rust arithmetic, not the older serial reference order.
It may be slower; no automatic timing-based selector is introduced.

The private AVX2 function has the only new unsafe boundary. Checked immutable
equal-length slices bound full 32-element tiles, unaligned 8-word/8-f32 loads and
the scalar remainder. No arbitrary pointer or code is accepted from peers.
Feature detection precedes every dispatch decision. No upstream kernel or new
dependency is copied into the runtime. This remains an experimental native
prototype, not a claim of superiority to every mature BF16 CPU backend.

## Import and lifetime

With mesh-model `bf16-cpu`, existing SHA-checked `Checkpoint` adds
`bf16_matrices(names,payload_limit)`. It accepts1–16 distinct explicitly named
nonempty rank-two BF16 tensors, verifies aggregate 2-byte payload before selected
allocation, then copies original little-endian words into owned tensors. F32,
F16, invalid rank, nonfinite data, duplicates and insufficient limits fail.
Existing file/header/count/integrity limits still apply. This is an owned
load-time copy, not mmap or zero-copy. Source bytes remain charged separately
while the checkpoint is retained; owned experts execute after it is dropped.

Example library use, after trusted checkpoint admission:

```rust
use mesh_engine::bf16::{Bf16GatedExpert, Bf16Kernel};
// checkpoint is an already checksum-verified mesh_model::Checkpoint.
let weight_budget = 64 * 1024 * 1024;
let mut weights = checkpoint.bf16_matrices(&["gate", "up", "down"], weight_budget)?;
let down = weights.pop().ok_or("missing down")?;
let up = weights.pop().ok_or("missing up")?;
let gate = weights.pop().ok_or("missing gate")?;
let expert = Bf16GatedExpert::new(gate, up, down, weight_budget)?;
let output = expert.execute(&input, expert.workspace_bytes()?, Bf16Kernel::Auto)?;
```

Enable with `--features bf16-cpu` for the relevant crate, or
`--features mesh-model/bf16-cpu` from the workspace when defaults are disabled.
Disable with a mesh-model-only no-default-features build or use explicit F32 APIs. Faer is independent; the
comparison example additionally requires `faer-cpu`. No normal CLI BF16 switch,
sparse scheduler or network-weight encoding is implemented by this adapter.
The later [managed generation path](automatic-catalog-generation.md) supplies
local full authored-generation coverage. [PERF-085](../benchmarks/real-auto-generation.md)
adds short independent OLMoE validation; broad production rollout remains unverified.
The later catalog extension provides explicit
mixed-format caching, without switching existing execution defaults.

## Numerical contract and diagnostics

Exact coefficient preservation does not imply equality to every F32 reduction.
The explicit portable and SIMD reductions match bit for bit in tested cases;
they need not match the older serial reference on ill-conditioned inputs.
No silent fallback, tolerance relaxation or reference replacement masks that.

`bf16-adapter-bench` uses authored coefficients only. It reproduces the earlier
seed/input generator for broad BF16, with and without rare exponent outliers,
three shapes and four seeds. Four vectors per case compare Auto, Portable,
faer and serial reference against independent f64 SwiGLU computations. Per-stage
checks isolate gate/up and down using the **same serial-hidden input** for down;
these are distinct from full-path f64 hidden states. F64 is wider precision,
not exact accumulation or an official model reference.

Two separate outcomes remain visible: `adapter_contract_passed` requires fixed
`1e-5+2e-4*abs(reference)` f64 agreement and Auto/Portable bit equality;
`legacy_parity_passed` retains agreement with the old serial F32 path. Either
failure returns exit1 after writing all results. Passing the first is not
reported as passing the entire diagnostic. The raw metrics permit independent
inspection of this distinction. Short real OLMoE validation is now in PERF-085;
it does not erase these adversarial cases or validate arbitrary model workloads.

Reproduce without `target-cpu=native` (portable artifact, runtime dispatch):

```text
cargo test -p mesh-engine --features bf16-cpu --lib --locked
cargo test -p mesh-model --features bf16-cpu,faer-cpu --lib --locked
cargo build --release -p mesh-model --features bf16-cpu,faer-cpu --example bf16-adapter-bench --locked
```

Run the built example with no arguments; `--smoke` uses odd 33/17 dimensions;
other arguments are rejected. It has no file/network input or provisioning.
It emits JSON, including source fingerprints. Fixed largest shape 2048/1024,
64 MiB logical weight budget and explicit per-expert workspace admission apply.
The benchmark holds comparison F32 weights concurrently; that process memory
does not represent a BF16-only deployment. Measured Windows results and
limitations are in [PERF-081](../benchmarks/performance-index.md).
