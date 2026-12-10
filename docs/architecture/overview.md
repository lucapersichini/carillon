# Architecture

## The Qwen3.6 ring today

```text
 coding agent (pi) ──► chat interface (127.0.0.1, OpenAI protocol, a key per account)
                              │ conversation port
   ┌──────────┐ ┌──────────┐ ┌──────────┐        ┌──────────┐
   │ node 0   │ │ node 1   │ │ node 2   │  ....  │ node n-1 │   one share of every layer each
   └────┬─────┘ └────┬─────┘ └────┬─────┘        └────┬─────┘
        └── UDP datagrams, one link per pair, keys of their own: the butterfly sums of every layer ──┘
   a supervisor on every PC: finds the others, holds the files, forms the ring, door on a local port
```

- **The model is cut across the nodes, not along its layers.** Every node holds the embedding table, the norms and the routers whole, and
  of every matrix its share: its key heads with their value heads (linear attention), its query heads with the key/value heads they read
  (full attention), the same neurons of every expert and of the shared one, its rows of the output head. At every layer each node computes
  its partial output of the mixer, the *butterfly* sums the partials, and the same for the experts. Nothing mixes heads before the output
  matrix, so the sum is the model's own up to the order of float additions. The output token is chosen over the split head.
  Code: [`crates/mesh-engine/src/qwen36/ring.rs`](../../crates/mesh-engine/src/qwen36/ring.rs),
  [`crates/mesh-engine/src/allreduce.rs`](../../crates/mesh-engine/src/allreduce.rs).
- **Partial sums travel as 4-bit or FP16 values** over UDP with a small window; each link has its own keys, made fresh at every start.
  Reading a long prompt is paced by the CPU work of these sums, not by the network ([PERF-303](../benchmarks/performance-index.md)).
- **Speed comes from guessing ahead:** the model's draft head proposes several tokens, copies from the text already read propose more
  when an answer repeats what was read, and the ring verifies them in one pass. Several users' rows are computed by lanes. The program
  chooses these options itself; nothing is configured by hand ([optional features](../optional-features.md)).
- **Node files** are built once from the checkpoint ([`qwen36-ring-bundle`](../../crates/mesh-model/examples/qwen36-ring-bundle.rs)):
  the same files serve rings of every size, and a PC needs two of them, about 11 GB, to take a place in a ring of 8 or 16 ([PERF-351](../benchmarks/performance-index.md)).
- **The supervisor** ([`apps/mesh-peer/src/supervisor`](../../apps/mesh-peer/src/supervisor)) runs on every PC: it finds the others by
  authenticated UDP beats, copies and checks node files over TCP (seals, a list signed by the ring's builder), plans the ring with the PCs
  that are there, starts the node, and forms a new ring when one leaves or joins. A PC can be a *guest* that only asks; its conversations
  are forwarded, sealed, to the PC holding node 0.
- **The chat interface and the coding agent** ([`apps/ring-chat`](../../apps/ring-chat)) speak the OpenAI chat protocol to the first
  node's conversation port, keep several conversations at once, and show the ring on an administration screen.
- **Why this shape, and what was decided when:** the [decision records](../adr/README.md), the
  [roadmap](../roadmap-qwen-product.md) and the [results](../results.md).

## Earlier development notes

The notes below were written as the project grew from a synthetic mesh through OLMoE experiments to the Qwen3.6 ring, in the order
things were built.

The [private-guest laboratory](../adr/0041-private-guest-session-laboratory.md)
combines the shared owner actor and two expert lanes across disjoint guest
filesystems. A trailing development-only opt-in permits private IPv4 expert
endpoints under existing mTLS; control remains loopback inside the coordinator.
No automatic discovery, token retry or K/V reconstruction is implied by the
harness's explicit worker restart. Physical capacity/scaling remains unverified.

The [first-layer reference](../adr/0027-bounded-first-layer-prefill.md) adds
model-agnostic selected embeddings, RMSNorm, RoPE and causal MHA/GQA to
`mesh-engine`. An opt-in local example checks real OLMoE text-derived activations
and feeds its Rust-computed last-token state into real sparse experts. Rank-one
norm weights join bounded checkpoint import. This reference path has explicit
payload budgets. [Bounded attention sessions](../adr/0028-bounded-kv-attention-sessions.md)
now add contiguous K/V reuse with immutable layer binding and error-atomic
appends. A complete decoder is still absent; production CLI, peer protocol and
backend defaults remain unchanged.

`mesh_model::DecoderLayer` now combines these operations with every-token sparse
FFN and both residuals. Its borrowed `DecoderSession` defers attention K/V commit
until the whole chunk, including provider calls and final outputs, succeeds.
This protects one layer; provider side effects are outside rollback. The [complete-layer ADR](../adr/0029-complete-moe-layer.md)
defines resource exclusions and the remaining whole-model boundary.

`DecoderStack` subsequently composes up to32 such layers with layer-qualified
expert callbacks and checked aggregate admission. `DecoderStackSession` nests
downstream completion before each upstream K/V commit: any returned error leaves
all old prefixes intact. It borrows immutable weights and never clones the cache.
The layer cap bounds recursion; transient admission conservatively sums layer
bounds. Provider work, weights and RSS remain separate. See
[ADR0030](../adr/0030-transactional-decoder-stack.md) and the distinct pretrained
two-layer experiment; generation and distributed stack coordination remain open.

The development stack example optionally reuses `GatedExpertCache` in its local
provider. Keys bind layer-qualified tensor names/content; owned decoded payload
stays within an explicit budget while expert execution borrows an entry. This
is measured separately from K/V reuse and leaves peer/backend defaults alone.
[ADR0031](../adr/0031-decoder-provider-cache-experiment.md) records the matched
trace comparison, failed small-cache reuse and separate RSS/source admission.

Windows client PCs are first-class peers. Windows Server is not a runtime or
network-coordination requirement. Optional Windows kernel acceleration must be
evaluated independently on supported client releases and retain ordinary
authenticated transports; an upstream Server-only test matrix does not establish
Windows11 support. The [local VM lab](../benchmarks/hyperv-lab.md) now targets
Windows11 guests; provisioning and test status must be read separately from the
implemented native Windows client runtime.

The runtime executes deterministic synthetic sparse computation locally or between universal peers. It does not load Transformer checkpoints. Requesting and serving are session roles in the same runtime, not distinct client/server products.

## Local execution

Configuration is validated before large allocation. A seeded generator initializes a registry of two-layer ReLU feed-forward experts and router projections. The router computes expert scores, orders by descending score with expert ID tie-breaking, selects top-k and normalizes selected scores with stable softmax. Expert outputs are aggregated in deterministic route order.

ComputeBackend separates weights from execution. ReferenceBackend is the numerical oracle; BlockedBackend and the matrixmultiply adapter provide alternative CPU execution without changing float32 weights. Storage ownership is explicit and model data are immutable during inference. Scheduling is deliberately sequential so peak temporary memory remains predictable. Memory budgets cover estimated payload, not total process RSS.

## Storage and distributed execution

`mesh-storage` implements partial materialization, versioned expert files, integrity checking, pinned handles, lazy loading, serialized single-flight acquisition and bounded LRU weight payload. See expert-cache.md and ADR0004. Storage location and compute location are independent. `PeerModel` adapts in-memory and cached models to the same peer runtime; see cached-peers.md and ADR0005.

Protocol v2 uses bounded length-delimited messages, actual-content model fingerprints, request IDs, serving subsets and deadlines; see protocol-v2.md and ADR0002. Explicit mutual TLS binds peer identity to a verified certificate and permits non-loopback endpoints; see authenticated-transport.md and ADR0003. Plaintext is loopback-only. No arbitrary code or filesystem paths are accepted from remote peers. Blocking TCP remains the baseline; optional QUIC and a bounded loopback libp2p control plane are described below.

Static placement sends every selected advertised expert to the configured provider and executes the remainder locally. Optional bounded persistent TCP/TLS sessions reduce connection setup; see persistent-sessions.md and ADR0006. A future ExpertScheduler should use RTT + transfer + queue + load + execution estimates and minimize parallel critical path subject to capacity. Cost estimates require calibration. Parallel expert execution, public-network DHT deployment, automatic placement and replication remain pending. QUIC/Candle/mmap/fusion feasibility and experimental priorities are recorded in research/transport-discovery-and-fusion.md.

Experimental QUIC now implements authenticated reused connections and one stream per request, with the same sequential model execution and bounded frame/lifecycle policies; see quic.md and ADR0007. Local A/B timings are mixed, so TCP/TLS remains the baseline. This does not yet exercise parallel multiplexing, loss or independent hardware.

## Consent and cooperation

The v2 codec now writes one final frame, with optional caller-owned scratch.
Persistent TCP/TLS client and provider handlers reuse bounded wire buffers;
decoded tensors remain owned. See ADR0020 and the CPU-only codec benchmark.
This reduces copies/allocations without changing wire bytes or claiming zero-copy.


Resource advertisement, availability and contribution accounting interfaces precede a public mesh. Local inference is not verified service to other peers. Background contribution requires explicit consent and CPU/RAM/disk/network limits. Public access must resist free-riding, Sybil identities, fabricated reports and collusion; none of these problems is solved by the local prototype. Bootstrapping and reputation need independent protocol design.

## Validation boundaries

Correctness precedes optimization. Optimized kernels match explicit numerical tolerances. Separate processes with complementary missing expert files pass plaintext/TLS correctness tests. Cold/warm application-cache experiments show bounded weight residency and higher latency than local execution. OS page cache is uncontrolled; no physical cold-disk claim is made. Synthetic FFNs cannot establish end-to-end LLM usefulness.

Two Windows11 Hyper-V guests now pass120exact synthetic outputs over TLS,
persistent TLS and QUIC in both directions, plus six bounded connection/handshake
faults. See [executed VM validation](../benchmarks/windows11-two-guests.md).
They validate separate guest stacks/isolation, not physical LAN or independent
hardware performance. Elevated management uses a separate UAC process; ordinary
development token remains unprivileged. Physical-PC scaling and real-model
integration remain pending; desktop UI remains separate future work.

Experimental `mesh-discovery` now provides stable Ed25519 identities, bounded loopback Kademlia artifact-provider lookup and signed inference endpoint assertions; see discovery.md and ADR0008. Discovery control transport is TCP/Noise/Yamux, distinct from inference TCP/TLS or QUIC. Explicit TLS pairing remains required. The five-identity laboratory finds providers through bootstrap intermediaries and executes cached experts; public discovery, NAT/relay behavior and multi-provider scheduling remain pending.

The subsequent `mesh-peer node` command now owns the DHT swarm and managed TLS service in one opt-in loopback process. It verifies offered weights before networking, derives provider keys from the actual serving subset, and stops refresh on service termination, duration expiry or observed loading errors. See unified-node.md and ADR0009. Remote records still age out by TTL; public enrollment, local request/control API and multiple trusted partners remain pending.

The subsequent replica increment supports up to eight explicitly trusted certificate leaves and metadata-only selection among at most four discovered candidates. Inbound TLS/QUIC use the explicit client allowlist; outbound transports keep a single target pin. Unavailable/incompatible providers can be skipped before execution, with no replay after commit. See replica-selection.md and ADR0010. This is static-priority availability selection, not automatic weight replication or a cost-aware parallel scheduler.
## Checkpoint component boundary

`mesh-model` imports explicitly named local F32/BF16 matrices through bounded,
SHA256-checked Safetensors snapshots. It depends on `mesh-engine` tensor types;
the peer/CLI do not depend on this importer. A development example wires imported
weights to the separate gated reference primitives and compares an isolated
OLMoE expert/router with PyTorch CPU. [ADR0023](../adr/0023-bounded-checkpoint-matrices.md)
records limits. The normal synthetic CLI/discovery remains separate. No checkpoint path,
Python code or arbitrary model code is accepted from a remote peer.
The subsequent `mesh_model::execute_sparse` callback orchestrates selected expert
execution and checked weighted accumulation. The development local provider
streams one real expert at a time; the adaptive scheduler remains separate.
[ADR0024](../adr/0024-provider-backed-sparse-aggregation.md)
and the [top8 comparison](../benchmarks/olmoe-sparse.md) describe executed scope.
`GatedExpertCache` subsequently adds optional decoded payload admission and LRU
ownership for that sequential real-weight provider. It returns borrowed immutable
experts, never an owned/Arc handle outside accounting. It is separate from the
synthetic concurrent cache; [ADR0025](../adr/0025-decoded-real-expert-cache.md)
documents source/RSS exclusions. Optional `real-model` now adds a validated local
catalog and real provider to the same Peer, reusing v2 compatibility and explicit
mutual TLS. [ADR0026](../adr/0026-real-expert-peer-catalog.md) describes identity,
budgets and the sequential cache; [two-process evidence](../benchmarks/real-peers.md)
checks complementary actual files against saved PyTorch outputs. This is a gated
FFN component, not a complete Transformer or real-model LAN capacity test.
The [two-Windows11-guest follow-up](../benchmarks/real-hyperv-peers.md) now verifies
the same real FFN across separate guest stacks on a private virtual switch;
physical LAN and full-model capacity remain unverified.


`mesh_engine::OutputHead` now provides immutable RMSNorm plus vocabulary-row
projection with checked normalized/logit workspace admission. It returns raw
logits and has no tokenizer, sampling or tied-weight policy. A new fallible
`DecoderStackSession::append_with` completion extends K/V transactionality through
this final stage; callback memory is separately admitted and provider side effects
remain outside rollback. [ADR0032](../adr/0032-bounded-output-head.md) distinguishes
actual full-vocabulary component checks on a truncated two-layer network from
complete-model predictions/generation; remaining layers are not implicitly run.


`mesh-model/text-tokenizer` optionally wraps deterministic Hugging Face BPE using
trusted SHA256-checked local JSON. Model-row bounds differ from registered IDs;
callers explicitly select special-token policies and request limits. Source and
semantic output bounds do not cap library metadata/scratch/RSS. No network/model
loading or generation loop is added. [ADR0033](../adr/0033-native-bpe-tokenizer.md)
records the feature boundary, binding parity and separate metadata-only layout
planning. Existing synthetic peers remain independent of tokenization.


The full-depth development prefill adapter composes the same generic components
with all16actual OLMoE layers. Its model-specific manifest/download logic stays
outside runtime/network crates. It admits dense payload and a separate expert
cache, validates every layer and performs native tokenization/head/first greedy
prediction on one token. [ADR0034](../adr/0034-full-model-selected-prefill.md)
distinguishes that fixed selected-weight fixture from arbitrary-prompt loading,
longer-context decoding, process-RSS admission and distributed-model execution.


The optional authenticated control actor borrows one decoder stack/head across
independent K/V contexts, with paused ready admission, owner-bound sequence and
position checks, idle expiry and bounded FIFO/I/O workers. The fixed development
adapter can now use an outbound pinned expert peer for even layer-qualified
experts, retaining odd experts locally. Control ALPN session/1 and expert RPC v2
remain separate; one actor owns the outbound TLS/persistent/QUIC transport for
both clients. Calls are sequential, errors discard the failed context without
implicit fallback, and payload budgets are distinct from RSS. See
[ADR0038](../adr/0038-shared-session-remote-experts.md) and
[the experiment](../benchmarks/shared-remote-experts.md). Public discovery,
arbitrary prompts and independent-machine scaling are not implied.


Optional grouped sparse dispatch exposes the router's sorted selected IDs to a
provider while keeping weighted aggregation order in the model runtime. Group
result payload is admitted separately, and grouped stack/pool appends preserve
all-layer K/V commit gates. The development provider uses two bounded lanes,
one local and one remote, joining started work before returning errors; the core
API owns no threads or network policy. Scalar APIs remain default. See
[ADR0039](../adr/0039-bounded-expert-groups.md) and PERF-052.


The separate repeated-load example profile keeps three admitted contexts under
2MiB K/V, bounds its queue/sockets/lifetime and permits successive expert
connection retirement/reopening. Optional control actors now return a trace
bounded by accepted sockets with anonymous owner ordinals and queue/backend
walls. Published client correlation distinguishes metadata queue wait from token
work and transport; lifecycle counts and sampled RSS have separate scopes.
See [ADR0040](../adr/0040-bounded-repeated-session-load.md) and PERF-053. This does
not change ordinary CLI participation or implement longer-context generation.

The opt-in shared three-lane adapter retains the same serial control backend and
owner-specific SessionPool, while sharing one model/cache and routing each
selected group to local/shard-zero/shard-two lanes. Cache budgets are explicit
payload bounds; advertisements and distinct trust pins are checked before use.
See [ADR0044](../adr/0044-shared-three-lane-sessions.md).
