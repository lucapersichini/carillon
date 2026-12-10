# Benchmarks, reports and raw results

Everything that was measured, with the means to check it.

- **[Performance index](performance-index.md)**: the single index. Every material cost, delay, failure, regression or improvement has a
  stable ID (`PERF-nnn`) with the hardware, the timing boundaries, the sample count, links to the harness and the raw results, and the limits.
  Measured causes are kept apart from hypotheses; unsuccessful experiments are kept; costs not measured are listed as not measured.
- **[Results by topic](../results.md)**: the same findings, grouped and summarised.
- **Reports** (`NAME.md`) explain one experiment; **raw results** (`NAME-results.json`, `.txt`) are what the programs printed; **harnesses**
  are the scripts and examples that produced them (the report names the command).
- **[Metadata policy](metadata-privacy.md)**: hostnames, accounts, local paths and endpoint addresses are anonymised before anything is
  published; numbers and stated limits are kept.
- **Cloud experiments** ran on rented x86-64 machines. The scripts that provisioned them are not published; the reports and raw results
  are, and each says what hardware it ran on.

## Folders

| Folder | Files | What |
|---|---|---|
| [`authenticated-session-results/`](authenticated-session-results/) | 9 |  |
| [`autoregressive-model-results/`](autoregressive-model-results/) | 14 |  |
| [`cloud-kit-nemotron-conversation/`](cloud-kit-nemotron-conversation/) | 4 | A conversation kept open on the ring |
| [`cloud-kit-nemotron-lightning/`](cloud-kit-nemotron-lightning/) | 27 | Cloud kit: the 16-node ring of Nemotron 3.5 Lightning with its draft layer (2026-11-23) |
| [`cloud-kit-nemotron-mtp/`](cloud-kit-nemotron-mtp/) | 8 | Cloud kit: the Lightning draft layer on the real checkpoint (2026-11-22) |
| [`cloud-kit-nemotron-pairs/`](cloud-kit-nemotron-pairs/) | 4 | Cloud kit: the pair screening and the quality of the integer stack by parts (PERF-231) |
| [`cloud-kit-nemotron-quality/`](cloud-kit-nemotron-quality/) | 4 | Coding quality of Nemotron 3 Nano on the ring |
| [`cloud-kit-nemotron-ring/`](cloud-kit-nemotron-ring/) | 16 | The cloud kit of the ring of the real Nemotron (ADR 0102 phase 3, PERF-213) |
| [`cloud-kit-qwen36/`](cloud-kit-qwen36/) | 12 | The cloud kit of Qwen3.6-35B-A3B (ADR 0103, steps 5 and 6): node files, quality and the ring of 16 run on 202… |
| [`complete-layer-results/`](complete-layer-results/) | 6 |  |
| [`cpu-decoder-results/`](cpu-decoder-results/) | 4 |  |
| [`cpu-faer-results/`](cpu-faer-results/) | 4 |  |
| [`cpu-parallel-results/`](cpu-parallel-results/) | 2 |  |
| [`decoder-cache-results/`](decoder-cache-results/) | 5 |  |
| [`decoder-stack-results/`](decoder-stack-results/) | 4 |  |
| [`full-prefill-results/`](full-prefill-results/) | 10 |  |
| [`hyperv-lab-results/`](hyperv-lab-results/) | 18 |  |
| [`kv-attention-results/`](kv-attention-results/) | 4 |  |
| [`native-tokenizer-results/`](native-tokenizer-results/) | 6 |  |
| [`natural-first-layer-results/`](natural-first-layer-results/) | 14 |  |
| [`olmoe-cache-results/`](olmoe-cache-results/) | 10 |  |
| [`olmoe-expert-results/`](olmoe-expert-results/) | 1 |  |
| [`olmoe-sparse-results/`](olmoe-sparse-results/) | 1 |  |
| [`output-head-results/`](output-head-results/) | 5 |  |
| [`parallel-group-results/`](parallel-group-results/) | 10 |  |
| [`private-guest-results/`](private-guest-results/) | 15 |  |
| [`qwen36-coding/`](qwen36-coding/) | 171 | How good Qwen3.6 on the ring is at writing code (roadmap R7): a fixed set of tasks with hidden checks |
| [`qwen36-drafted-review/`](qwen36-drafted-review/) | 12 | Review of the drafts for several writers (PERF-340, PERF-341), before the ring run of PERF-342 |
| [`qwen36-reading-profile/`](qwen36-reading-profile/) | 12 |  |
| [`qwen36-real-all-layers/`](qwen36-real-all-layers/) | 4 |  |
| [`qwen36-sample-cost-2026-12-07/`](qwen36-sample-cost-2026-12-07/) | 7 |  |
| [`real-hyperv-results/`](real-hyperv-results/) | 6 |  |
| [`real-peer-results/`](real-peer-results/) | 7 |  |
| [`real-quic-guest-results/`](real-quic-guest-results/) | 4 |  |
| [`real-transport-results/`](real-transport-results/) | 5 |  |
| [`session-load-results/`](session-load-results/) | 10 |  |
| [`shared-remote-results/`](shared-remote-results/) | 7 |  |
| [`shared-session-results/`](shared-session-results/) | 5 |  |
| [`two-pc-test/`](two-pc-test/) | 13 | The two-PC test (PERF-337): one node's computing, a ring of two and the cost of the sums, on two ordinary PCs… |
| [`windows-udp-send-cost/`](windows-udp-send-cost/) | 16 | Windows UDP send cost: bare tests (PERF-295) |
| [`writing-review/`](writing-review/) | 30 | The harnesses of the review of writing speed (PERF-339) |

## Reports

| Report | What |
|---|---|
| [activation-census](activation-census.md) | How much of an expert could be left out, and what would it cost? |
| [adaptive-operations](adaptive-operations.md) | Cached faer/CSE selection with bounded preparation |
| [approximate-experts](approximate-experts.md) | Leaving out the small neurons of an expert: free up to 1% of the energy, then it costs |
| [ask-floor](ask-floor.md) | The floor of an ask of the owners: 60 microseconds on the wire and 6 to wake a thread, against 237 that the product spends outside the owne… |
| [attention-output-rows](attention-output-rows.md) | The attention output projection asked from the owners: 1.8% slower, the same logits to the bit; the idea is closed |
| [attention-rows](attention-rows.md) | Does asking the owners for the query, key and value rows make one user faster? |
| [authenticated-sessions](authenticated-sessions.md) | Authenticated bounded session-control prototype |
| [autoregressive-model](autoregressive-model.md) | Bounded full-depth autoregressive and process experiment |
| [bf16-adapter](bf16-adapter.md) | Owned BF16 CPU adapter: authored validation and diagnosis |
| [block-operations](block-operations.md) | Reusing identical block operations, not only weight storage |
| [bounded-refresh](bounded-refresh.md) | Explicit cost refresh |
| [cached-peers](cached-peers.md) | Independent cached peer processes |
| [catalog-bf16](catalog-bf16.md) | BF16 catalog/cache integration: authored file-backed MoE |
| [catalog-cache-profile](catalog-cache-profile.md) | Authored cache replay and cloud profile forwarding |
| [cloud-cpu-baseline](cloud-cpu-baseline.md) | Full-checkpoint CPU comparison and recovery confirmation |
| [cloud-expert-profile](cloud-expert-profile.md) | Real OLMoE expert phase profile: partial campaign |
| [cloud-full-checkpoint](cloud-full-checkpoint.md) | Full checkpoint generation: cloud-only pilot results |
| [cloud-pilot](cloud-pilot.md) | Three-node cloud pilot — 2026-10-26 |
| [complete-layer](complete-layer.md) | One complete real MoE decoder layer on every supplied token |
| [context-cost](context-cost.md) | The attention of Qwen3-30B-A3B costs a decode step 40 to 80 ms more at a context of 512 tokens and about 1 s more at 4,000, on this machine… |
| [controlled-discovery](controlled-discovery.md) | Controlled late-provider discovery validation |
| [core-separation](core-separation.md) | Does the speed of a user divide because the cores of a node are shared? |
| [cpu-decoder-baseline](cpu-decoder-baseline.md) | Resident synthetic decoder CPU comparison |
| [cpu-faer](cpu-faer.md) | Sequential faer CPU backend: expert and dense ablation |
| [cpu-gated-kernels](cpu-gated-kernels.md) | Opt-in f32 SwiGLU CPU kernel comparison |
| [cpu-local-parallelism](cpu-local-parallelism.md) | Bounded local expert parallelism |
| [cpu-workspace](cpu-workspace.md) | CPU workspace reuse and limited operator fusion |
| [decoder-cache](decoder-cache.md) | Decoded expert cache on a real two-layer trace |
| [decoder-stack](decoder-stack.md) | Two distinct pretrained decoder layers |
| [default-dense-threads](default-dense-threads.md) | Default dense threads on the real resident pilot |
| [defaults-together](defaults-together.md) | With nothing set, the ring of sixteen runs the defaults together: every bit the same and 3.0% faster than the explicit values of the earlie… |
| [dense-bf16-weights](dense-bf16-weights.md) | BF16 dense weights on the real resident pilot |
| [dense-handoff](dense-handoff.md) | Dense hand-off and the expert thread curve on the real resident pilot |
| [dense-lowbit](dense-lowbit.md) | Qwen3's attention matrices as low-bit copies: q and k at 4 bits with v and o at 5 cost a layer about what the experts' 4/5 copy costs; the… |
| [dense-thread-resident](dense-thread-resident.md) | Dense thread budget on the real resident pilot |
| [dense-thread-scaling](dense-thread-scaling.md) | Dense projection thread budget: local synthetic scaling |
| [discovery-phases](discovery-phases.md) | DHT lookup phase attribution |
| [discovery](discovery.md) | Five-identity loopback provider discovery |
| [dispatch-layers](dispatch-layers.md) | Where do the 21.9ms of the expert phase of a token go? |
| [distributive-catalog](distributive-catalog.md) | Real-expert distributive execution versus faer |
| [early-discovery](early-discovery.md) | Incremental discovery and authenticated early selection |
| [exact-reuse](exact-reuse.md) | Exact weight deduplication and distributive CPU experiment |
| [exact-vector-paths](exact-vector-paths.md) | The session peer's router, scores, rotation and sums computed side by side: 11.9% faster, every bit the same |
| [expert-handoff](expert-handoff.md) | Do long-lived threads make the expert hand-off faster for one user? |
| [expert-replicas](expert-replicas.md) | Each expert on two owners: one user 18% faster, the logits unchanged |
| [expert-threads](expert-threads.md) | Expert threads on the real resident pilot |
| [expert-tokens-curve](expert-tokens-curve.md) | On the nodes' AMD cores a second token costs a quarter of a call more, a group of four tokens a decode is slower than a group of two, and t… |
| [full-prefill](full-prefill.md) | Full-depth OLMoE one-token prefill |
| [gated-reference-validation](gated-reference-validation.md) | Gated reference validation |
| [generation-bf16](generation-bf16.md) | PERF-083: default Auto provider in complete authored generation |
| [glibc-confirmed-on-sixteen](glibc-confirmed-on-sixteen.md) | On the ring of sixteen the glibc build is 12.5% faster than musl and gives the same bits: nine runs of nine |
| [glibc-vs-musl](glibc-vs-musl.md) | Binaries built for glibc are 11.6% faster than the musl ones, and not bit-identical: the C libraries disagree on the last bit of sine and c… |
| [helper-sharing](helper-sharing.md) | Are the users waiting for the helper threads of the owners? |
| [hyperv-lab](hyperv-lab.md) | Dedicated local Hyper-V lab |
| [initial-results](initial-results.md) | Initial local CPU measurements |
| [kv-attention](kv-attention.md) | CPU K/V reuse on the first real attention layer |
| [lan-peer](lan-peer.md) | Two-PC authenticated inference check |
| [local-remote](local-remote.md) | Matched local and remote expert workloads |
| [lockstep-batching](lockstep-batching.md) | What serving several sessions in lockstep buys on the four-peer pilot |
| [lossless-reuse](lossless-reuse.md) | Authored lossless storage and operation-reuse experiment |
| [low-bit-better-quantizer](low-bit-better-quantizer.md) | With the down matrix at 5 bits and gate and up at 4 the experts keep the model (+0.0003 nats, 5.04 bits a weight) and one user runs 1.28 ti… |
| [low-bit-copy-only](low-bit-copy-only.md) | With the 4/5 copy as the only form of an expert, an owner holds 2.17 GiB instead of 4.70 (0.46 of the exact owner's memory, 0.32 of the own… |
| [low-bit-copy-shipped](low-bit-copy-shipped.md) | Shipping the 4/5 copy to the nodes instead of the BF16 weights cuts an archive to 0.41, the preparation and delivery by 3 minutes and an ow… |
| [low-bit-expert](low-bit-expert.md) | On the nodes' cores a whole expert at 3 bits takes 0.136 ms a call against 0.280 for the 12-bit layout (2.03 times faster), at 4 bits 0.155… |
| [low-bit-kernel-against-wake](low-bit-kernel-against-wake.md) | On four nodes the spinning wait of the helpers is what makes one wake 29% to 53% slower than two; with helpers that give their core up one… |
| [low-bit-kernel-rows-apart](low-bit-kernel-rows-apart.md) | With the two rows of a pair a range apart, every two-row kernel is faster from memory too: the expert at 4/5 bits takes 0.086 ms (3.2 times… |
| [low-bit-kernel](low-bit-kernel.md) | A whole low-bit expert at 4/5 bits takes 0.10 ms from memory, 2.7 times less than split12; waking the helpers once saves 10%; two rows at a… |
| [low-bit-quality-and-speed](low-bit-quality-and-speed.md) | With the experts at 4 bits one user runs 1.28 times faster, and the plain quantizer costs 6.6% of perplexity; at 3 bits 1.30 times and 25%,… |
| [low-bit-sixteen-nodes](low-bit-sixteen-nodes.md) | On the ring of sixteen the 4/5 copy makes a user 1.18 to 1.37 times faster with one row at a time and two wakes of the helpers; the plan ma… |
| [low-bit-token-profile](low-bit-token-profile.md) | With the shipped 4/5 copy on the ring of sixteen a token takes 17.3 ms for one user and 36.2 for eight: the asks of the owners are 59% of i… |
| [mesh-users](mesh-users.md) | What happens to the speed of a user when several users use the mesh at once |
| [methodology](methodology.md) | Benchmark methodology |
| [multi-user-local-study](multi-user-local-study.md) | Several users on the ring: reading the same expert once for two users is worth under 3%; fewer bytes per token is the only lever that moves… |
| [native-tokenizer](native-tokenizer.md) | Native tokenizer parity and model-layout admission |
| [neuron-predictors](neuron-predictors.md) | A 3-bit copy of the gate and up, used only to choose, finds the neurons an expert needs |
| [neuron-selection](neuron-selection.md) | Computing only the neurons a 3-bit copy picks keeps the next word and makes one user slower |
| [node-bandwidth](node-bandwidth.md) | What a node with more memory bandwidth does to the speed of the four-peer pilot |
| [node-restart](node-restart.md) | Provider crash and endpoint migration |
| [olmoe-cache](olmoe-cache.md) | Real-expert decoded-cache evaluation |
| [olmoe-expert](olmoe-expert.md) | First real pretrained expert/router validation |
| [olmoe-natural](olmoe-natural.md) | Natural-text first-layer OLMoE reference |
| [olmoe-sparse](olmoe-sparse.md) | Real OLMoE top8 FFN aggregation |
| [online-estimates](online-estimates.md) | Online estimates and placement stability |
| [output-head](output-head.md) | Final normalization and full-vocabulary projection |
| [parallel-expert-groups](parallel-expert-groups.md) | Bounded local/remote expert groups |
| [partial-capacity](partial-capacity.md) | Complementary stores and varying routes, PC to server VM |
| [persistent-sessions](persistent-sessions.md) | Reused TCP/TLS sessions versus one request per connection |
| [pipelined-requests](pipelined-requests.md) | Pipelined expert requests on the real resident pilot |
| [private-guest-sessions](private-guest-sessions.md) | Shared sessions and parallel experts on two Windows guests |
| [prompt-qkv-from-owners](prompt-qkv-from-owners.md) | The prompt's query, key and value rows asked from the owners: 1.6% faster, every bit the same, below the margin fixed beforehand |
| [prompt-qkv-sixteen-owners](prompt-qkv-sixteen-owners.md) | The prompt's rows from sixteen owners are slower than from eight, and the owners' own time shows why: it is not where the time goes |
| [protocol-v2-results](protocol-v2-results.md) | Protocol v2 validation and measurements |
| [qkv-owners](qkv-owners.md) | Query, key and value rows from 8 of the 16 owners: 2.6% faster for one user, the same logits to the bit |
| [quic-comparison](quic-comparison.md) | QUIC versus persistent TCP with identical mutual TLS |
| [qwen3-30b-a3b-ring16](qwen3-30b-a3b-ring16.md) | Qwen3-30B-A3B runs on sixteen nodes with the same logits in the three arms, 13.8 tokens a second for one user and 54 to 55 for eight togeth… |
| [qwen3-copy-speed](qwen3-copy-speed.md) | The 4/5 copy of Qwen3-30B-A3B's experts makes a user 1.107 times faster at one user and 1.252 at eight, an owner needs 2.4 GiB instead of 5… |
| [qwen3-dense-bench](qwen3-dense-bench.md) | On three nodes the attention matrices of Qwen3 as 4/5 copies are read in 22 ms a token with two threads and 18 with four, against 30.9 ms t… |
| [qwen3-final-copies](qwen3-final-copies.md) | The attention copy and the experts' copy together make a Qwen3 user 1.26 times faster (1.38 with four threads, 19.6 tokens a second) and ei… |
| [qwen3-heads-and-guesses](qwen3-heads-and-guesses.md) | The attention by heads over the owners is exact and 1.28 times faster per token; verifying guessed tokens costs 17 to 21 ms a row and wins… |
| [qwen3-layer0-reference](qwen3-layer0-reference.md) | Layer 0 of the real Qwen3-30B-A3B runs through the engine with the output of the Hugging Face layer to 9.3e-07 of its largest value, the sa… |
| [qwen3-tiny-reference](qwen3-tiny-reference.md) | The engine reproduces the Hugging Face Qwen3 MoE implementation on tiny random models: the logits agree to 6.2e-05, the same experts are ch… |
| [qwen3-token-profile](qwen3-token-profile.md) | Where the time of a Qwen3-30B-A3B token goes on sixteen nodes: 82 per cent of a decode step is three reads of BF16 words (experts 22.6 ms,… |
| [real-auto-generation](real-auto-generation.md) | PERF-085: original BF16 Auto on complete OLMoE generation |
| [real-auto-preflight](real-auto-preflight.md) | PERF-084: real-checkpoint Auto comparison preparation |
| [real-cache-corrected](real-cache-corrected.md) | Corrected catalog cache RAM sweep (PERF-086, 2026-10-30) |
| [real-cache-sweep](real-cache-sweep.md) | PERF-086: real OLMoE expert-cache budget sweep |
| [real-hyperv-peers](real-hyperv-peers.md) | Real OLMoE experts across two Windows11 guests |
| [real-multi-provider](real-multi-provider.md) | Real same-token execution across three lanes |
| [real-peers](real-peers.md) | Real OLMoE expert execution between peers |
| [real-transports](real-transports.md) | Real gated experts over QUIC |
| [reduced-copy-codec](reduced-copy-codec.md) | Reduced-copy v2 codec experiment |
| [refresh-policy](refresh-policy.md) | Refresh selection and budget experiment |
| [repeated-session-load](repeated-session-load.md) | Repeated three-user shared-session laboratory |
| [replica-health](replica-health.md) | Replica health cooldown: matched batch experiment |
| [replicas](replicas.md) | Two trusted replicas and a preferred-provider outage |
| [resident-cloud-long-decode](resident-cloud-long-decode.md) | Resident pilot: equal-CPU colocated control and 32-prediction decode |
| [resident-cloud-pilot](resident-cloud-pilot.md) | Four-peer resident capacity pilot on real OLMoE (cloud) |
| [resident-peer-local](resident-peer-local.md) | Complete resident shards: functional checks |
| [reuse-audit-real](reuse-audit-real.md) | Real OLMoE expert reuse census |
| [reuse-audit](reuse-audit.md) | Exact reuse census: preparation for real weights |
| [ring-of-eight](ring-of-eight.md) | Eight owners with every expert on two: 36% faster than four owners at the same memory per node, 14% faster than today's best, the same logi… |
| [ring-of-sixteen](ring-of-sixteen.md) | Sixteen owners with every expert on two: 8% faster than the ring of eight at half the experts a node, 23% faster than four owners, the same… |
| [roundtrips](roundtrips.md) | Fewer RPCs: direct metadata reuse and same-provider expert grouping |
| [routed-network-costs](routed-network-costs.md) | Windows network baseline and three expert sizes |
| [routed-server](routed-server.md) | First routed-network Windows server experiment |
| [routed-transports](routed-transports.md) | TCP/TLS versus QUIC between the development PC and server VM |
| [runtime-adaptive-catalog](runtime-adaptive-catalog.md) | Adaptive catalog execution across weight eviction |
| [runtime-etw](runtime-etw.md) | Optional ETW in the Windows peer runtime |
| [same-bits-on-any-libc](same-bits-on-any-libc.md) | With the sine and cosine from the libm crate, the glibc build gives the bits that musl gave: six runs of six |
| [scheduler](scheduler.md) | First cost-aware scheduler experiment |
| [several-users-sixteen](several-users-sixteen.md) | On the ring of sixteen each user keeps 81%, 62% and 42% of one user's speed with two, four and eight users, and reading the same expert onc… |
| [sharded-head](sharded-head.md) | Row-sharded vocabulary head on the real resident pilot |
| [shared-multi-provider](shared-multi-provider.md) | Shared sessions with two pinned providers |
| [shared-remote-experts](shared-remote-experts.md) | Shared sessions with a separate expert worker |
| [shared-sessions](shared-sessions.md) | Shared weights and bounded token-round-robin sessions |
| [source-buffer-cloud](source-buffer-cloud.md) | Real OLMoE source-allocation comparison (PERF-087) |
| [source-buffer-reuse](source-buffer-reuse.md) | Authenticated source-buffer reuse (PERF-087) |
| [spectrum-census](spectrum-census.md) | The weights are neither low-rank nor Toeplitz: the spectrum of OLMoE's matrices |
| [split12-capacity](split12-capacity.md) | What the split layout buys in capacity, and what the faster derivation costs at load |
| [split12-layout](split12-layout.md) | The fixed 12-bit split layout against BF16 inline, on real experts and the cloud CPU |
| [split12-pilot](split12-pilot.md) | The 12-bit split layout on the four-peer resident pilot |
| [ssd-cache](ssd-cache.md) | Synthetic disk-backed expert cache |
| [staggered-start](staggered-start.md) | Do users slow each other down because their requests arrive together? |
| [step-profile](step-profile.md) | Where the time of a step goes on the session peer: 4.2 ms of a 23.5 ms step are scalar code, and the prompt is 14% of the speed we report |
| [tls-results](tls-results.md) | Authenticated TLS loopback measurements |
| [token-breakdown](token-breakdown.md) | Where the time of a token goes on the four-peer pilot |
| [unified-node-validation](unified-node-validation.md) | Unified node lifecycle validation |
| [users-away-from-the-rows](users-away-from-the-rows.md) | With eight users on the ring of sixteen, users on nodes that hold no attention rows each make 10.7% more tokens per second, and the rows on… |
| [validation](validation.md) | First iteration validation |
| [weight-census](weight-census.md) | What the real BF16 weights allow: entropy, repeats and the kernel rate on the cloud CPU |
| [weighted-low-rank](weighted-low-rank.md) | Weighting the low rank by the real inputs helps, and does not find the active neurons |
| [where-a-users-time-goes](where-a-users-time-goes.md) | With eight users on the ring of sixteen, 56% of the time a user loses is spent waiting for experts and 30% for the attention rows: the owne… |
| [windows-etw](windows-etw.md) | Windows ETW evaluation |
| [windows11-two-guests](windows11-two-guests.md) | Two Windows11 client peers: executed validation |
| [wire-codec-and-allocator](wire-codec-and-allocator.md) | The codec is not slow, the allocator of musl is: threads that allocate together take 20 times as long |
