# Bounded full-depth autoregressive and process experiment

Development adapters extend the [one-token experiment](full-prefill.md) to two
greedy predictions from the fixed prompt `The`. The native first prediction is
fed back as the next input; the second pass uses position-one RoPE and two-key
causal attention at all sixteen layers. This is a two-step trajectory, not an
arbitrary-prompt/chat loader, quality evaluation or long-context generation test.

## Preparation and local reference

Use the same pinned Apache-2.0 OLMoE revision and verified fixtures as the previous
guide, existing development Python/PyTorch CPU, tokenizers0.22.1 and Windows
curl.exe. No Python dependencies are installed or used by the Rust runtime.

```powershell
python benchmarks/olmoe-generation-oracle.py --natural .local-lab/olmoe-natural-20261025 --stack .local-lab/olmoe-stack-20261025 --head .local-lab/olmoe-head-20261025 --source .local-lab/olmoe-full-20261025 --output .local-lab/olmoe-generation-20261025 --tokenizers-path .local-lab/natural-python
cargo run -p mesh-model --example compare-generation --features text-tokenizer --release --locked -- .local-lab/olmoe-generation-20261025
```

The oracle independently recomputes entire causal prefixes in PyTorch rather
than copying Rust's incremental K/V procedure. Only demanded experts and selected
embedding rows are fetched. Previously verified immutable bundles/ranges are
hard-linked. Existing three-range concurrency,2GiB successful-body cap,6GiB
initial free-space admission and1GiB floor apply. Raw parts and packed files both
remain local: body bytes are not physical allocation. `--resume` requires the
same source identity and an exited previous preparer; `--offline` additionally
rejects missing verified ranges. No automatic retry, deletion or cleanup.

Rust verifies the native greedy IDs/decoded bytes and every full-vocabulary
logit against the independent prefix oracle. Final hidden values retain the
component tolerance `2e-5 + 2e-4*abs(reference)`; logits retain the declared
full-depth budget `1e-4 + 2e-4*abs(reference)`. Counts exceeding the old component
logit threshold are still reported. No tolerance is adjusted silently. At the
second position an injected typed head-budget failure must preserve all sixteen
K/V positions at one; explicit retry advances them to two. Expert/cache/network
side effects are outside this transaction and may repeat on explicit retry.

Limits remain separate:2GiB dense payload,840MiB/35-entry decoded local expert
cache,16MiB stack workspace,1MiB K/V,4MiB head workspace and bounded verified
source snapshots. Each step's native prediction, not a supplied reference ID,
selects the next input embedding. Only the fixture's two positions are admitted.

## Existing peer runtime bridge

```powershell
python benchmarks/prepare-generation-catalog.py --source .local-lab/olmoe-generation-20261025 --output .local-lab/olmoe-generation-catalog-20261025
cargo build -p mesh-peer --example full-model-peer --features model-generation --release --locked
cargo build -p mesh-peer --bin mesh-peer --release --locked
./benchmarks/full-model-processes.ps1 -Source .local-lab/olmoe-generation-20261025 -Catalog .local-lab/olmoe-generation-catalog-20261025 -Output .local-lab/generation-persistent-trial -Transport persistent
```

Optional Cargo feature `model-generation` implies `real-model` and
`mesh-model/text-tokenizer`; ordinary CLI/default builds remain synthetic.
Disable by omitting the feature and not invoking the development adapters.
Requires PowerShell7 for the process harness, existing trusted local source,
release binaries and same-volume hard links. The harness creates fresh local
certificate identities and starts/stops only its own children. Server binds
loopback only; no VM, firewall, driver, external-server or cloud changes.

Coordinates map to protocol-v2 IDs `layer*64+expert` (0..1023). A flattened
catalog concatenates the actual routers for model/shape identity; its router
is never used to choose experts. The decoder's original per-layer routers still
select top8. Even expert IDs execute in the provider process, odd IDs in the
coordinator. Both use the existing universal peer runtime and exact mutual TLS
certificate pins. The server's real-expert cache is420MiB. The coordinator also
loads an8MiB directory router; unused directory-cache capacity is not allocated
resident expert payload. Weights remain accessible on one shared host: this is
not a demonstration that the model exceeds one computer's capacity.

Transport options: `tls` per invocation, `persistent` TLS session, `quic`.
Select with `-Transport`; persistent is the harness default. Each remote call
has a10-second I/O deadline. Server CPU/loading is synchronous and not preempted
by this timeout. Rust expert dispatch remains sequential in this experiment;
remote execution here establishes composition, not parallel speedup. Model
hash/shape, advertised inventory, authenticated identity, request ID, tensor
length/finiteness and numerical oracle checks all remain enforced. No peer paths
or arbitrary code cross the wire. Intermediate activations are visible to the
trusted provider; TLS does not hide them from its operator.

## Bounded concurrency observation

Run a separate `-Transport tls -Users 1` baseline, then `-Transport tls -Users 2`
with new output directories. Two users start separate complete decoder processes
and share the sequential per-request provider. Each has its own K/V and local
cache. This intentionally duplicates dense weights in the coordinators rather
than implementing a shared-weight multi-session daemon. Only one or two users
are admitted by the harness; there is no public admission service or global RAM
quota. Persistent/QUIC two-user variants are rejected: the current laboratory
servers serve sequential connections, so a persistent connection can monopolize
the server. This limitation must be fixed before claiming multi-user fairness.

Results include launch offsets, inference/init walls and100ms sampled Windows
working-set peaks per process and combined. These are sampled observations,
not enforced OS limits or exact peak RSS. Provider-prepare and compute costs are
nested; remote invocation includes transport, queue, provider loading/compute
and serialization and cannot be called pure network latency. Queue waiting is
not instrumented independently. Fault-injection work is separate from successful
step walls but included in total process/trial wall. Do not derive generation
throughput from a wall containing initialization and intentional failure/retry.

Single fixed-order trials on one shared Windows host do not establish a causal
transport ranking, fairness, independent-hardware capacity or scaling. No raw
activations, generated text, personal paths, identities or endpoint addresses
are published. Measurements and failures belong to **PERF-048** in
[the single performance index](performance-index.md).

## Executed Windows results

All six native trajectories pass: one local, three single-session transports,
and two concurrent TLS clients. Each predicts IDs806then2181 from prompt ID510.
Each checks100,608logits and4,096final hidden values against independent PyTorch
prefixes; the intentional second-position failure/retry preserves positions.
Logit max errors are5.435943603515625e-5 and2.765655517578125e-5; old component
threshold violations27and0. The declared full-depth logit criterion is unchanged.

Local successful step walls5397.2661/5857.0597ms, rejected head pass7132.4274ms,
initialization1507.11ms, whole command20.2625081s. Preparation/execution nested
in the successful walls:4206.1674/788.3634ms and4474.0282/964.4ms respectively.
The840MiB cache gets0hits/384misses/349evictions across the three executed passes;
there is no warm-cache benefit. K/V payload524,288bytes, max admitted stack
workspace1,591,424bytes, dense payload1,494,761,472bytes; local-only RSS unmeasured.

| Process trial | Successful step0 / step1 ms | Whole trial ms | Sampled combined resident bytes |
|---|---:|---:|---:|
| TLS, one client |4596.8949 /5618.2638|17585.3025|2866114560|
| Persistent TLS, one client |4910.8034 /5770.1112|17820.2107|2867064832|
| QUIC, one client |4752.9287 /5681.2742|17678.3630|2868731904|
| TLS, two clients, client0 |9044.6126 /9409.4534|29161.9100 (shared)|5286670336 (shared)|
| TLS, two clients, client1 |9055.3960 /9427.5699|same trial|same trial|

Each client makes170remote calls, including the intentional failure pass; local
calls214. The whole trial includes initialization, failure/retry and coordination,
so the rows are not tokens-per-second throughput measurements. One fixed-order
sample cannot establish a transport winner or speedup. The two-user observation
shows increased per-session latency and memory; similar completion times in one
trial are not a fairness guarantee. Server queue delay is still unmeasured.

Preparation downloaded1,207,967,744verified new body bytes in847.7059414s wall;
2015.8668343s summed requests overlap. The224selected expert bundles reuse128old
ones and add96new experts. Raw+packed data remain local. An initial native run
failed after20.6615984s while reporting workspace: it queried a third append
after filling the two-position session. The adapter now records workspace before
each admitted append. That failure is retained; no numerical criterion changed.

See [sanitized evidence](autoregressive-model-results/) and PERF-048 for offline
replay, validation commands and remaining limits. No VM or cloud was provisioned
for these measurements; this does not establish benefit beyond one host.
