# Full-depth OLMoE one-token prefill

This development experiment executes **all sixteen actual pretrained layers**,
selected embeddings, final RMSNorm and the entire50,304-row output head on CPU.
The fixed generic prompt is `The`, one token under the pinned native tokenizer.
It verifies the first greedy next-token ID and decoding against PyTorch; there
is no feedback loop, sampling/chat interface or arbitrary-prompt model loader.
Earlier [head checks](output-head.md) used a deliberately truncated two-layer
network. Those results must not be presented as this full-depth scope.

## Reproduce

Reuse the trusted ignored fixtures from the previous guides. At least6GiB free
disk is required initially; the preparation is a substantial bounded download.

```powershell
python benchmarks/olmoe-full-prefill-oracle.py --natural .local-lab/olmoe-natural-20261025 --stack .local-lab/olmoe-stack-20261025 --head .local-lab/olmoe-head-20261025 --output .local-lab/olmoe-full-20261025 --tokenizers-path .local-lab/natural-python
cargo run -p mesh-model --example compare-full-prefill --features text-tokenizer --release --locked -- .local-lab/olmoe-full-20261025
```

Preparation needs existing Python/PyTorch CPU, tokenizers0.22.1, Windows curl.exe,
HTTPS and same-volume hard-link support for verified reuse. No dependencies are
installed by this script. The Rust comparison needs no Python/network/admin,
guest, GPU or cloud. Its feature is optional `text-tokenizer`; ordinary synthetic
CLI/peer behavior remains unchanged. Disable by not invoking the script/example.

The model is `allenai/OLMoE-1B-7B-0924` at Apache-2.0 revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`. Config/layout and the pinned tokenizer
digest are checked. HTTP fetches exact tensor ranges, verifies lengths/headers,
and records per-range and bundle SHA256. The trusted local manifest carries
expected digests into Rust snapshots. This is trusted-source HTTPS plus pinned
revision/integrity checking, not validation against untrusted peer-provided hashes.

At most2GiB of successful verified range bytes, three concurrent requests and a
1GiB remaining free-space floor. Reservations include in-flight requests. Raw
part files and packed expert bundles remain local, so disk use can approach
twice downloaded tensor bytes. Reused source/head bundles are hard links and
share underlying data. Do not mutate reused files in place. Original fixture
files, headers, paths, activations and logits remain ignored. Generic prompt and
test logic are public; published result artifacts contain numerical aggregates.

Use `--resume` with the same arguments/output directory only **after** the
previous invocation has exited. It verifies identity, bundle selections/digests
and completed range bodies before reuse; individual range journals recover
completed transfers if the aggregate journal update was interrupted. There is
no automatic retry loop. Preserve failed/partial logs. Range elapsed times can
overlap under concurrency: their sum is not additive wall time or pure network
transport latency. Do not run two preparers against the same output directory.
Optional `--offline` requires `--resume`: it rejects any missing/unverified range
instead of attempting HTTP. Omit it to permit bounded downloads on resume.

## Numerical and transactional checks

PyTorch independently computes every actual layer from the selected embedding,
including attention, both normalizations/residuals, full-softmax top8 routing
and SwiGLU experts. Rust compares every layer's2048hidden values before building
the stack, then all50,304logits. Layer components retain the existing mixed
tolerance `2e-5 + 2e-4*abs(reference)`. The initial full-depth head comparison
fails that threshold on27near-zero logits, max error5.435943603515625e-5. This
failed run is retained. Recomputing the same head in PyTorch on native hidden
states also produces24violations; native and PyTorch heads on identical native
inputs have zero component-tolerance violations. FP64 head diagnostics isolate
upstream hidden-state propagation from head-reduction error; they are not an
FP64 whole-model oracle. The reference PyTorch head recomputes bit-identically.

Full-depth logits use a separately declared `1e-4 + 2e-4*abs(reference)` budget;
the relative term and all intermediate component criteria remain unchanged.
The report still counts violations of the original component threshold rather
than hiding them. No numerical kernel, weights, routing or outputs are changed
to fit the reference. First greedy prediction agrees independently. This narrow
error budget is recorded for this experiment, not a universal precision or
quality guarantee. Each layer's expert inventory is checked independently.

Full-stack, cached prefill and head-error/explicit-retry modes additionally
check the final logits and greedy result. A downstream budget error after all
expert calls must preserve every position at zero; retry ends every position
at one. Source loads/evictions already performed are outside rollback. Shared
bounded bundle loaders also serve the prior two-layer example, whose regression
comparison is executed separately.

Optional `--diagnostics NEW_LOCAL_JSON_FILE` on the Rust example writes native
final hidden values/logits and intermediate error summaries before checking
the final logits. It is absent by default and uses create-new semantics rather
than overwriting a file. Keep this activation data in ignored local storage.
For numerical investigation only, run `benchmarks/olmoe-full-roundoff.py` with
explicit `--source`, `--diagnostics` and a new `--output` JSON path. It needs
development PyTorch and can allocate an additional FP64 head matrix; it reports
aggregates, not speedups. Omit both to disable diagnostics. Source/native full
arrays remain local; compare summaries may be published after metadata review.

The prompt has **one token at position zero**: RoPE is identity and attention
has one key. This cannot establish correct longer-prefix attention, multi-token
generation or model quality. Existing MHA/GQA/KV tests and two-layer multi-token
evidence cover their narrower scopes. Next test additional positions before
calling the complete decoder a working arbitrary-text generator.

## Accounting and timing

Explicit limits:2GiB aggregate dense-weight payload,840MiB decoded expert LRU,
16MiB stack workspace,1MiB K/V,4MiB head workspace,224MiB head source/512MiB
decoded head,33MiB other source snapshots,64MiB per-layer attention decode,
24MiB one expert and1MiB expert workspace. Parsed JSON, inputs, output collection,
allocator/parser/loader scratch and process RSS remain separate/unmeasured.
Initialization is outside inference wall; provider preparation and expert/head
execution are nested phases. Per-layer comparisons are inside the diagnostic
layerwise wall, and final comparisons are outside stack mode wall.

The cache deliberately holds fewer experts than a complete routed pass. Fixed
mode order/single sample, shared Windows resources/page cache and prep reuse do
not support a mode speedup or SSD-I/O claim. This is local CPU correctness and
bounded payload observation, not a LAN/QUIC experiment, physical RAM-capacity
demonstration or distributed generation. No host/guest networking/drivers change.
Measurements, preparation failures/recovery and limits are indexed as **PERF-047**
in [the single performance index](performance-index.md).
