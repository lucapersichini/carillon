# Final normalization and full-vocabulary projection

This local CPU reference experiment adds the actual OLMoE final RMSNorm and
50,304-row output head to the [existing first-two-layer validation](decoder-stack.md).
The checkpoint has **16 layers**: only the first2 run here. These are logits
from a deliberately truncated diagnostic network, not full-model predictions,
generated tokens, quality scores or an operational language model.

## Reproduction and scope

Use the earlier trusted ignored two-layer fixture and a new dedicated directory.
Preparation requires Python/PyTorch CPU, HTTPS/curl.exe and2GiB free disk:

```powershell
python benchmarks/olmoe-head-oracle.py --source .local-lab/olmoe-stack-20261025 --output .local-lab/olmoe-head-20261025
cargo run -p mesh-model --example compare-decoder-stack --release --locked -- .local-lab/olmoe-stack-20261025 --head-check .local-lab/olmoe-head-20261025
```

Preparation pins `allenai/OLMoE-1B-7B-0924` revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5` (Apache-2.0), fetches only the last
shard's bounded header, final norm and entire output matrix via exact HTTP
ranges of at most16MiB, with a224MiB new-byte ceiling. It does not fetch the
complete checkpoint or execute remote Python/model code. PyTorch independently
normalizes the earlier saved two-layer reference states and projects all three
tokens over the full vocabulary. Oracle SHA256 binds the upstream fixture.
Source is BF16 promoted to F32; CPU reference uses no production Python.

The Rust example verifies SHA256 snapshots and oracle binding, then runs full,
tokenwise and mixed2+1 modes. Every logit is compared against PyTorch using the
existing `2e-5 + 2e-4*abs(reference)` tolerance. Dispatch inventories and cached
positions must match. A fourth path deliberately supplies one byte less than
the head's required budget after real expert execution; both K/V positions must
remain zero. Explicit retry must produce all reference logits. A separate unit
test rejects the head after a previously committed prefix and checks retry;
numeric overflow must also preserve stack state.

## Resources and timing boundaries

The head retains412,090,368bytes of F32 matrix weights plus8192bytes of norm
weights. The206,049,456-byte BF16 source snapshot is dropped after decode;
it coexists with decoded weights during loading. The importer admits224MiB
source and512MiB decoded matrix payload. The head admits4MiB per invocation;
its three-row normalized-hidden/logit payload bound is628,224bytes. Stack
scratch8MiB and K/V1MiB are separate; downstream head memory is **additional**
to stack admission. Example output collection/JSON, inputs, immutable attention
weights, loader scratch, metadata and allocator/RSS are excluded from those
bounds. RSS is unmeasured. Raw range files plus repacked bundles consume extra
ignored disk space. This head is resident, not streamed or quantized.

The example uses the existing840MiB decoded expert cache across modes, initially
empty. Thus first and later modes have different loading conditions: **do not
claim mode speedups from these fixed-order single samples**. Component loading,
oracle preparation and K/V creation are outside mode wall. `head_ms` is nested
inside mode wall; the rejected call is timed separately from retry. Full mode
does not append to its separately constructed diagnostic session (positions0),
while incremental/retry ends at[3,3]. Cache effects/provider work survive an
output failure by design; only K/V and positions are transactional.

`--head-check` is absent by default, mutually exclusive with `--cache-bench`;
omit it for the earlier comparison. Unknown/extra arguments reject. Runtime
CLI, peer/default cache behavior and networking do not change. No guest, driver,
admin privilege or cloud is required. Raw weights, activations, logits, headers
and local paths stay ignored; published evidence contains aggregates and generic
Windows metadata. RAM activations/weights retain ordinary privacy limitations.

Actual costs/checks are indexed as **PERF-045** in
[the single performance index](performance-index.md). Next: Rust tokenization,
remaining layer admission/loading and bounded generation validation; no inference
quality, complete model capacity or distributed scaling claim follows here.
