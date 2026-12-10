# Architecture decision records

One record per design choice: the problem, the options weighed, the choice and what was measured. Several records were written
*before* the experiment, with a prediction, and completed after it; the status line of each says where it stands.
The measurements they cite are in the [performance index](../benchmarks/performance-index.md).

| ADR | Title |
|---|---|
| [0001](0001-cpu-baseline.md) | retain the reference CPU path; measure native alternatives |
| [0002](0002-model-aware-peers.md) | content identity and explicit expert advertisements |
| [0003](0003-mutual-tls.md) | mutual TLS with explicit leaf-certificate pairing |
| [0004](0004-local-expert-cache.md) | Streaming expert files and pinned payload cache |
| [0005](0005-cached-peer-execution.md) | Run universal peers over demand-loaded experts |
| [0006](0006-bounded-persistent-sessions.md) | Persistent TCP/TLS baseline before QUIC comparison |
| [0007](0007-experimental-quic.md) | Optional authenticated QUIC baseline |
| [0008](0008-stable-identity-and-discovery.md) | stable node keys and bounded loopback Kademlia |
| [0009](0009-unified-peer-lifecycle.md) | one owner for inference and provider publication |
| [0010](0010-trusted-replica-selection.md) | bounded trust sets and metadata-only replica failover |
| [0011](0011-bounded-replica-health.md) | bounded local replica failure memory |
| [0012](0012-incremental-verified-discovery.md) | opt-in incremental discovery with metadata overlap |
| [0013](0013-two-lane-cost-scheduler.md) | opt-in measured-cost scheduling over two serial lanes |
| [0014](0014-online-cost-observations.md) | bounded online costs, freshness and switching margins |
| [0015](0015-explicit-cost-refresh.md) | bounded explicit cost refresh |
| [0016](0016-refresh-selection-budget.md) | explicit refresh selection and wall admission budget |
| [0017](0017-partial-stores-and-trace-oracle.md) | partial materialization and an external trace oracle |
| [0018](0018-bounded-metadata-and-expert-batches.md) | bounded direct metadata reuse and expert grouping |
| [0019](0019-caller-owned-cpu-workspaces.md) | opt-in caller-owned CPU workspaces and limited fusion |
| [0020](0020-single-buffer-v2-codec.md) | single-buffer v2 encoding and bounded session scratch |
| [0021](0021-opt-in-runtime-etw.md) | optional Windows runtime ETW |
| [0022](0022-gated-expert-reference.md) | explicit gated expert and routing reference |
| [0023](0023-bounded-checkpoint-matrices.md) | bounded Safetensors matrices and a real OLMoE expert oracle |
| [0024](0024-provider-backed-sparse-aggregation.md) | provider-backed sparse aggregation |
| [0025](0025-decoded-real-expert-cache.md) | bounded decoded real-expert LRU |
| [0026](0026-real-expert-peer-catalog.md) | opt-in real expert catalog in the universal peer |
| [0027](0027-bounded-first-layer-prefill.md) | bounded first-layer CPU prefill reference |
| [0028](0028-bounded-kv-attention-sessions.md) | bounded attention sessions with K/V reuse |
| [0029](0029-complete-moe-layer.md) | complete pre-norm MoE layer and transactional session |
| [0030](0030-transactional-decoder-stack.md) | bounded decoder stack with nested K/V commit |
| [0031](0031-decoder-provider-cache-experiment.md) | measure existing decoded cache in the decoder provider |
| [0032](0032-bounded-output-head.md) | bounded output head and downstream cache transaction |
| [0033](0033-native-bpe-tokenizer.md) | optional native tokenizer and explicit model ID contract |
| [0034](0034-full-model-selected-prefill.md) | full-model one-token prefill from demanded expert snapshots |
| [0035](0035-bounded-autoregressive-peer-validation.md) | bounded greedy feedback before distributed scaling |
| [0036](0036-bounded-token-session-pool.md) | share immutable decoder weights under bounded token turns |
| [0037](0037-authenticated-session-control.md) | bounded authenticated control actor around the shared pool |
| [0038](0038-shared-session-remote-experts.md) | bridge shared control sessions to existing expert peers |
| [0039](0039-bounded-expert-groups.md) | explicit grouped sparse dispatch with bounded local/remote lanes |
| [0040](0040-bounded-repeated-session-load.md) | repeated authenticated load with bounded dispatch observations |
| [0041](0041-private-guest-session-laboratory.md) | explicit private-guest expert laboratory |
| [0042](0042-bounded-cloud-pilot-preparation.md) | bounded cloud pilot before target-scale deployment |
| [0043](0043-real-multi-provider-groups.md) | bounded real groups across two remote providers |
| [0044](0044-shared-three-lane-sessions.md) | share a bounded three-lane provider across control owners |
| [0045](0045-gated-cpu-kernel-evaluation.md) | keep real SwiGLU reference default after SIMD-capable comparison |
| [0046](0046-dense-projection-baseline.md) | Explicit dense projection CPU policy, reference default |
| [0047](0047-bounded-local-expert-pool.md) | Opt-in bounded local resident expert pool |
| [0048](0048-sequential-faer-cpu-evaluation.md) | Optional sequential faer dense/expert CPU candidate |
| [0049](0049-cloud-cpu-baseline-selection.md) | Explicit local cloud CPU backend baseline |
| [0050](0050-opt-in-expert-phase-profiling.md) | Opt-in expert phase wall clocks |
| [0051](0051-exact-weight-reuse-experiment.md) | measure exact reuse and distributive sums separately from quantization |
| [0052](0052-cached-expert-kernel-selection.md) | conservative cold selection, cached hot dispatch |
| [0053](0053-catalog-adaptive-decision-lifetime.md) | separate adaptive decisions from decoded weights |
| [0054](0054-read-only-exact-reuse-census.md) | inspect real-weight reuse before enabling execution |
| [0055](0055-real-weight-reuse-census-decision.md) | retain faer for the current block reuse strategy on sampled OLMoE experts |
| [0056](0056-matched-real-expert-distributive-benchmark.md) | compare exact distributive grouping against faer on resident experts |
| [0057](0057-reject-current-scalar-group-kernel.md) | do not promote the current exact scalar-group kernel |
| [0058](0058-experimental-bf16-owned-cpu-adapter.md) | original-BF16 storage with an experimental opt-in CPU adapter |
| [0059](0059-shared-typed-catalog-cache.md) | share a typed bounded LRU across explicit F32/BF16 catalog execution |
| [0060](0060-default-auto-managed-generation.md) | default Auto in managed local catalog generation |
| [0061](0061-opt-in-dense-projection-thread-budget.md) | opt-in dense projection thread budget |
| [0062](0062-default-dense-projection-threads.md) | dense projections use up to two threads by default |
| [0063](0063-bf16-dense-weights-in-the-resident-pilot.md) | the resident pilot keeps dense attention and vocabulary weights as original BF16 |
| [0064](0064-default-expert-threads.md) | BF16 experts run on up to two threads by default |
| [0065](0065-persistent-dense-row-hand-off.md) | single-token dense projections use the persistent row helper |
| [0066](0066-row-sharded-dense-projections.md) | row-sharded dense projections across peers (stage 1 adopted) |
| [0067](0067-pipelined-expert-requests.md) | the requests of a layer to one owner are pipelined on its connection |
| [0068](0068-lossless-weight-representation-limits.md) | what a lossless representation of the BF16 weights can and cannot give |
| [0069](0069-resident-split12-layout.md) | the resident form of low-escape BF16 matrices is the fixed 12-bit split layout |
| [0070](0070-cache-accounts-resident-bytes.md) | the expert cache accounts the bytes an expert really occupies |
| [0071](0071-byte-aware-expert-placement.md) | experts are placed on peers by the bytes each peer admits |
| [0072](0072-lockstep-batching.md) | several sessions advance in lockstep and share one read of the weights |
| [0073](0073-concurrent-resident-owners.md) | a resident owner serves many session peers at once, and every node can be a session peer |
| [0074](0074-callers-do-not-queue-behind-helpers.md) | a caller computes the chunk of a busy kernel helper itself (tried, no effect, not adopted) |
| [0075](0075-query-key-value-rows-on-the-owners.md) | the query, key and value rows of a decode step are asked from the owners (stage 2 of ADR 0066) |
| [0076](0076-long-lived-threads-for-the-expert-hand-off.md) | the experts of a layer are handed to the owners with long-lived threads |
| [0077](0077-activation-census-of-the-experts.md) | count how much of an expert could be left out (activation census), without changing any result |
| [0078](0078-experts-on-two-owners.md) | each expert on two owners, so that the experts of a layer can be balanced |
| [0079](0079-approximate-experts-end-to-end.md) | what leaving out the small entries of an expert costs in the logits, measured end to end on real text |
| [0080](0080-spectrum-census-of-the-weights.md) | spectrum census of the weights (how low-rank, Toeplitz or circulant the real matrices are) |
| [0081](0081-activation-weighted-low-rank.md) | measure low rank and neuron prediction on the inputs the model really sees, not on the weights alone |
| [0082](0082-neuron-selection-with-a-low-bit-chooser.md) | compute only the neurons a 3-bit copy picks, and measure whether one user gets faster at no cost in the next word |
| [0083](0083-more-owners-for-one-user.md) | spread the experts over more owners and measure whether one user gets faster at the same memory per node |
| [0084](0084-sixteen-owners-for-one-user.md) | spread the experts over sixteen owners and measure whether one user gets faster still |
| [0085](0085-query-key-value-rows-from-fewer-owners.md) | ask the query, key and value rows from fewer owners than the experts are spread over |
| [0086](0086-attention-output-rows-from-the-owners.md) | ask the output projection of the attention from the owners |
| [0087](0087-profile-of-the-phases-of-a-step.md) | time the phases of a step on the session peer, the prompt and the decode steps apart |
| [0088](0088-exact-vector-paths-on-the-session-peer.md) | compute the session peer's scalar paths side by side, in the same order, so that every bit stays the same |
| [0089](0089-prompt-rows-from-the-owners.md) | ask the owners for the prompt's query, key and value rows, all the tokens together |
| [0090](0090-prompt-rows-from-all-sixteen-owners.md) | ask all sixteen owners for the prompt's query, key and value rows, and time what the owners spend |
| [0091](0091-what-an-ask-costs-apart-from-the-owners-computation.md) | measure what an ask of the owners costs apart from the owners' computation |
| [0092](0092-nodes-binaries-against-glibc.md) | 0092-nodes-binaries-against-glibc.md |
| [0093](0093-the-same-bits-on-any-c-library.md) | make the engine's sine and cosine independent of the C library, so that the glibc build gives the bits that the project has kept |
| [0094](0094-the-glibc-build-on-the-ring-of-sixteen.md) | confirm on the ring of sixteen that the glibc build, with the rotation on the libm crate, is faster and gives the same bits |
| [0095](0095-what-is-fast-and-exact-is-the-default.md) | what is fast and exact is the default, so that nobody has to know the options |
| [0096](0096-several-users-at-once-what-is-tested.md) | several users at once: what is tested, in what order, and what is predicted |
| [0097](0097-low-bit-weights-what-is-tested.md) | low-bit weights: what is tested, in what order, and what is predicted |
| [0098](0098-a-qwen3-moe-model-what-is-built-and-tested.md) | a Qwen3 mixture-of-experts model: what is built, what is tested, in what order, and what is predicted |
| [0099](0099-is-the-chain-through-one-node-the-right-shape-for-a-cpu-ring.md) | is the chain through one node the right shape for a CPU ring? What a layer's synchronisation costs when more nodes share its work |
| [0100](0100-seventy-tokens-a-second-for-one-user-heads-over-the-owners-several-tokens-a-pass-cpu-kernels.md) | seventy tokens a second for one user: the attention by heads over the owners, several tokens a pass, kernels for the CPU |
| [0101](0101-seventy-tokens-a-second-for-one-user-on-ordinary-pcs-with-the-hybrid.md) | seventy tokens a second for one user on ordinary PCs with the hybrid model: the stack of levers, what is measured, what decides it |
| [0102](0102-the-real-nemotron-h-model-in-rust-checked-against-the-models-own-code.md) | the real Nemotron-H model in Rust, checked against the model's own code |
| [0103](0103-qwen3-6-35b-a3b-on-the-ring.md) | Qwen3.6-35B-A3B on the ring of sixteen: what splits, what is new, in what order, and what is predicted |
