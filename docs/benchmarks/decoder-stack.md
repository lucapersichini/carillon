# Two distinct pretrained decoder layers

The opt-in `compare-decoder-stack` development example validates the first two
actual OLMoE layers in local CPU F32 arithmetic. BF16 source weights are promoted
to F32. The model and revision are the same pinned Apache-2.0 checkpoint as the
[complete first-layer experiment](complete-layer.md). This adds layer 1's own
norms, projections, router and experts; it does not apply layer 0 twice.

Three supplied tokens from the earlier fixed natural-text prefix enter both
layers. The independent PyTorch oracle reuses the saved layer-0 prefix output
(causal attention makes it independent of later tokens), then explicitly computes
layer-1 RMSNorm, Q/K normalization, RoPE, causal attention, residual, full-softmax
top8 routing, SwiGLU experts and final residual. It records all token routes.
No arbitrary upstream model code is executed. This checks supplied-token hidden
states, not final logits, token selection or text generation.

## Reproduce

First prepare the trusted, ignored fixtures from the linked first-layer guide.
Use a new output directory and at least 2GiB free disk space:

```powershell
python benchmarks/olmoe-stack-oracle.py --natural .local-lab/olmoe-natural-20261025 --layer .local-lab/olmoe-layer-20261025 --output .local-lab/olmoe-stack-20261025
cargo run -p mesh-model --example compare-decoder-stack --release --locked -- .local-lab/olmoe-stack-20261025
```

Python/PyTorch and HTTPS are development-only preparation dependencies. The
production Rust runtime gains no Python dependency. Exact checked HTTP ranges
fetch only demanded tensors from the pinned shard, with a 384MiB new-download
cap. Verified source bundles are copied under layer-qualified filenames. Raw
range bodies, redirect headers, weights, activations and local paths remain
ignored. Publication contains numerical aggregates and generic Windows metadata.
Disk use includes copied layer-0 bundles and both raw/new packed layer-1 tensors.

The Rust example validates fixed geometry, bounded JSON and SHA256 snapshots;
then compares full, tokenwise and mixed (2+1) modes to saved PyTorch output using
`2e-5 + 2e-4*abs(reference)`. It checks each layer's exact per-token dispatch
inventory independently of cross-layer callback order, and synchronized final
K/V positions. Finally it completes layer 0 then fails the first layer-1 expert:
both positions must remain zero. An explicit retry must match the oracle.
Synthetic tests additionally exercise a failure after nonempty prefixes.

## Memory and timing interpretation

Example budgets: 8MiB aggregate stack scratch, 1MiB aggregate K/V, 33MiB source
snapshot, 64MiB decoded attention matrices per layer, 24MiB decoded expert and
1MiB provider workspace. Those are different accounting domains. Weights,
inputs, parsed oracle, source bytes and provider allocations are excluded from
stack scratch; RSS is unmeasured. The provider streams one expert at a time,
with no decoded-cache reuse. K/V is fixed at construction; reset retains it.
Stack admission uses a conservative sum, not an exact RSS measurement.

Mode wall excludes immutable-layer initialization, cache initialization and
oracle/download preparation. Provider load/read/hash/parse/decode and FFN
execution are nested inside mode wall and must not be added to it. Fault and
retry walls are separate from successful mode walls. This is one diagnostic
sample in fixed mode order, without controlled power/load/page cache: no mode
speedup, cache gain or end-to-end generation throughput is established.

Executed results, check walls and limitations are indexed as **PERF-043** in
[the single performance index](performance-index.md). Next: controlled decoded
expert-cache A/B, final norm/head and tokenization, then bounded generation and
independent-hardware capacity validation. No VM/cloud or driver change is needed
for this numerical increment.


Subsequent opt-in `--cache-bench` reuses this fixture with the existing decoded
LRU and rotated empty/replay trials. See [PERF-044 and cache comparison](decoder-cache.md).
The default mode and historical PERF-043 evidence above remain unchanged.
