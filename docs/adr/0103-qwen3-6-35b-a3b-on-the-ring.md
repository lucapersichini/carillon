# ADR 0103: Qwen3.6-35B-A3B on the ring of sixteen: what splits, what is new, in what order, and what is predicted

Date: 2026-11-27. Status: **proposed; steps 1 to 3 done, step 4 done on one PC with a stand-in** (see their results below). The owner asked for the plan ("Yes"), step 1 ("Yes"), step 2 ("Yes, go ahead") and step 3 ("Go ahead"); every download, every paid campaign and every execution of model-written code is asked from them first. The model stays Nemotron 3 Nano until the owner decides otherwise.

## Why

The owner wants their own coding agent, also for harder work. On the public figures read on 2026-11-27 Qwen3.6-35B-A3B is the strongest model found at the Nano's size (SWE-bench Verified 73.4, Pro 49.5, from secondary sites, not checked against the publisher's card; the Nano's card says 38.8 on SWE-bench with the OpenHands harness, Lightning's 51.6 on Verified). The owner chose not to measure the original model on its own first. [ADR 0098](0098-a-qwen3-moe-model-what-is-built-and-tested.md) set it aside as a second adapter several times the size of the one for Qwen3.

## The model

From the publisher's [config.json](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json) and the reference implementation, `modeling_qwen3_5_moe.py` of `transformers` (main branch, read on 2026-11-27; the revision of both is to be pinned at step 1):

- 40 layers, hidden size 2,048, vocabulary 248,320, untied head, BF16, 262,144 positions. Three layers of **gated delta-net** ("linear attention") then one of full attention, ten times.
- **Linear attention** (30 layers): 16 key heads and 32 value heads of 128, a causal depthwise convolution of 4 over the q, k and v channels, a decay and a rate per value head, a state of 128 x 128 per value head (32-bit), an RMS norm per value head and a gate, one output matrix. Value head `j` uses key head `j / 2`.
- **Full attention** (10 layers): 16 query heads and 2 key/value heads of 256, RMS norm per head on q and k, rotary embedding on a quarter of each head (base 10,000,000), a sigmoid gate on the output (the query matrix is twice as wide).
- **Experts** (every layer): 256 routed of intermediate size 512, 8 a token (softmax over all 256, then the top 8 renormalized), SiLU-gated (`gate`, `up`, `down`), one shared expert of 512 with a scalar sigmoid gate.
- Norms are `x / rms(x) * (1 + w)`. A multi-token-prediction layer and a vision tower are in the checkpoint: **neither is part of this plan.**

## How it splits on sixteen nodes

Every count divides exactly by 16 (and by 8): a node holds 1 key head and its 2 value heads, 1 query head and the key/value head that head uses, 32 neurons of every expert (routed and shared), 15,520 rows of the vocabulary.

By the reference's code **nothing mixes heads before the output matrix** in either kind of attention (the convolution is per channel, the recurrence and the norms per head), so a node computes its heads and the partial outputs are summed over the butterfly, as the Nano's Mamba-2 and attention shares are. The router needs the whole row (it is read by every node, as today); the routed weights and the shared expert's gate are per-token scalars a node applies to its own partial sum.

| | Nano (today) | Qwen3.6 |
|---|---:|---:|
| Exchanges of a token (butterfly steps) | 52 x 4 = 208 | 80 x 4 = 320 |
| A row on the 8-bit wire | 2,772 B | 2,112 B |
| Weights of a node, BF16 (arithmetic) | 4.5 GB (measured) | about 5.3 GB, 1.0 of it the embedding table |
| Cache of a position a node (32-bit, as the ring keeps it today) | 6 KB | 20 KB |
| State that does not grow, a node | a few MB | about 4 MB |

## What is reused and what is new

**Reused as they are:** the links, the butterfly and the 8-bit wire; the split of the output head; the conversation kept open (commands, saved points); the node jobs and the cloud kit; the safetensors reading.
**Reused with changes:** the engine's gated expert (reference and BF16 kernels, to be cut by neurons), the attention with per-head q/k norms of the Qwen3 adapter, the router (softmax over all experts and then the top 8 renormalized is the selected softmax the engine already has), the bundle format.
**New:** the gated delta-net layer (calculation, share, state, saved points); partial rotary and the output gate; the zero-centred norms; the model's description from its config; the chat and tool-call format (to be read from the tokenizer's template, a download to ask for); the integer shortcuts for these matrices and their quality gate. **The integer stack of the Nano does not carry over by itself, and its speed with it.**

The ring's code today is written around the Nano (`nemotron_ring.rs`: its three layer kinds, the squared-ReLU experts). Step 3 puts the layer kinds behind one interface (what a node computes, its partial output, its state, its saved point), so that a further model adds layers and not a second ring. The Nano's tests must give the same bits before and after.

## The steps

Each ends with a check written before it runs. A failed check is explained before the next step; nothing is tuned until it passes.

| | Step | Check | Needs |
|---|---|---|---|
| 1 | Pin the revision; a tiny random checkpoint and the reference's outputs | the reference reads every tensor | torch (CPU) and transformers on this PC: **download, ask first** |
| 2 | The whole tiny model in Rust, one process | logits within 2e-3 of the reference at every position, same routes; a cached session gives the bits of the whole-sequence read | local |
| 3 | The layers behind one interface; the shares of 1, 2, 4, 8, 16 nodes | the Nano's tests give the same bits as before; Qwen's ring equals one process (4-byte wire); saved points | local |
| 4 | The real widths: bundles and sixteen processes with a stand-in checkpoint, one node started late | the rehearsal of the Nano's kit passes | local, about 7 GB of disk |
| 5 | The real model's bundles and a first ring run, BF16: coherent text, memory, speed | memory at most 8 GB a node; text I read and show | **cloud, ask first** (bundles about USD 1, run about USD 3) |
| 6 | The integer shortcuts and their quality gate | the project's rule: at most +0.03 nats, upper end under +0.05 | local, then **cloud, ask first** (about USD 2) |
| 7 | The agent: the model's format, the same tasks as PERF-246 and harder ones | reported against the Nano's | **cloud and code execution, ask first** |

Step 5's stand-in for a full reference: layer 0 and one full-attention layer of the real weights against `transformers` (about 1 GB by byte ranges, **download, ask first**), as ADR 0098 did for Qwen3.

Storage: the bundles of a second model in the persistent bucket are about 85 GB, about USD 2 a month on top of what is kept there now. Cloud figures above are rough and are estimated again before each launch.

## Predicted speed (derived, not measured)

From PERF-237's Nano (at an emulated 1 Gbit/s with a switch 45.2 tokens a second, 13.6 ms of exchange in a 22 ms pass; no emulated card 67.7 and 6.0 ms): the exchange of Qwen's 320 smaller steps against 208, with about the Nano's compute (about 3 billion active weights in both).

- **Once the integer shortcuts exist: 30 to 40 tokens a second at 1 Gbit/s** (60%), against the Nano's 45; **45 to 60 with no emulated card** (60%). Lower if the compute is dearer than the Nano's: the Nano skips the experts' zero neurons (squared ReLU) and SiLU gives none to skip.
- In BF16, before them: markedly slower; the Nano's own BF16 reference read 37 against 66 (PERF-243, wire included).

A long prompt's first token is not predicted: the delta-net reads a prompt through a recurrence per head and its cost on the ring is unknown.

## Risks

- **The shortcuts may not hold quality on this model** (on Lightning the integer stack alone read outside the rule, PERF-231). Then the product is slower, or the model is not changed.
- **The gain may not reach the agent:** the public scores come with the publisher's harness, full precision and long reasoning; ours is not that.
- **The cache of the full-attention layers** is 3.3 times the Nano's (20 KB a position a node); storing it in 16 bits would halve it, to be checked for quality.
- **Length of the work:** a new kind of layer, its share and its integer kernels. ADR 0098 estimated it as several times the Qwen3 adapter; no duration is promised.
- **License and format** (Apache-2.0 and an XML-like tool-call format, from secondary sources) are to be read from the publisher's files at step 1.

## Result of step 1 (2026-11-27)

The owner approved the download ("Yes"): torch 2.15.0 (CPU) and transformers 5.24.1 from PyPI, about 180 MB downloaded, 842 MB installed, in an environment of its own outside the repository. Nothing of the real model's weights was downloaded.

- **Pinned:** `Qwen/Qwen3.6-35B-A3B` revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7` (Apache-2.0 in the repository's metadata; BF16, 26 shards, 71.9 GB, 35.95 billion parameters; a `chat_template.jinja` among the files). Read from the model's page, not from a download.
- **The reference:** [qwen36-tiny-reference.py](../benchmarks/qwen36-tiny-reference.py) writes a tiny random model (eight layers `LLLF LLLF`, every count a multiple of 8) in the published layout and records the reference's outputs: `crates/mesh-model/tests/data/qwen36-tiny` (1.6 MB).
- **The check passed:** the reference's multimodal class loads the folder with no unexpected or mismatched key and nothing missing but the vision tower, and gives the same logits (141 tensors). The names of layer 0 are those of the published index, 18 of 18; the names of the full-attention layers are the reference's and were not seen in the published index (step 5). The published dtypes of `A_log` and `dt_bias` are assumed F32 until then.
- **Found:** the reference itself, reading one token at a time with its cache, differs from its whole-sequence read by up to 7e-4 in the logits (largest logit 4.2). The difference starts at about 1e-6 in the first layers and grows gradually, also when both reads use the same recurrence: it reads as float32 rounding amplified by this tiny model (the cause was not pinned down; in float64 the reference's kernel does not run). Step 2's tolerance (2e-3 against the reference) stays; the Rust engine's own two ways of reading must give each other's bits.

## Result of step 2 (2026-11-28)

The owner's "Yes, go ahead". Built: `mesh_engine::qwen36` (the text model in one process: delta-net, full attention, experts, router, norms, rotary embedding, state carried between calls) and `mesh_model::qwen36` (config and weights, in both layouts of the names). Library only: no node, bundle or command uses it yet.

**The check passed** on the tiny model (`crates/mesh-model/tests/qwen36_tiny.rs`): the logits are within 1.4e-3 of the reference's at every one of the 100 positions (limit 2e-3; the reference's own step-by-step read is within 2.0e-4 of ours at positions 64 on), every layer takes the same experts in the same order, reading in pieces gives the bits of the whole read on one and on four threads, and the greedy continuation is the reference's.

**What failed first, and why it is not a fault of the code.** The first version of the test also held every intermediate stream to 2e-3, and the delta-net of layer 6 read 2.2e-3 (up to 2.9e-3 after layer 7). Fed the reference's own stream before every layer (`forward_given`), every layer is within 1.7e-5 (median about 1e-6) and the logits within 1.2e-6: each layer computes what the reference computes, and the difference of the whole model is float32 rounding that this tiny random model amplifies from layer to layer, as the reference's own two ways of reading do (up to 1.3e-3 inside it). The committed test holds each layer to 1e-4 on the reference's inputs, and the whole model's logits to the plan's 2e-3 with the intermediate streams to 1e-2.

Also: 348 tests of `mesh-engine` and `mesh-model` pass, no new clippy warning. **Not done:** the real weights; the ring split; integer kernels; speed (rows one at a time, not measured); the tokenizer and the chat format.

## Result of step 3 (2026-11-28)

The owner's "Go ahead". Built: `mesh_engine::qwen36::ring` (a node's share, for a power-of-two number of nodes that divides the heads, the experts' neurons and the vocabulary), a conversation with saved points on it, and `mesh_model::qwen36::load_qwen36_ring` (a layer of the checkpoint at a time). A layer of Qwen is built as a share of itself, so one process and the ring run the same code. Library only: no bundle and no node program.

**A change from the plan.** The plan put the layer kinds behind one interface, so that there would be no second ring. What was built is the common interface one level up: Qwen has its own pass over its layers and Nano's is not rewritten, which would have risked its bits and its speed. Shared: the links, the butterfly and the wire, the choice of the token over a split head, and the conversation (`RingSequence`: read, write the next token, save, go back).

**Checks passed** (`crates/mesh-model/tests/qwen36_ring.rs`, the tiny model, 4-byte wire): a ring of one node is the model in one process bit for bit; on the same input every layer of 2, 4 and 8 nodes is within 5.2e-6 of the layer in one process (only the order of the additions) and the nodes hold the same stream; running free, the logits are within 3.4e-4 with the same top token at all 100 positions; a sequence cut into passes gives the same bits; a conversation on 1 and 4 nodes (read in turns, saved point, another branch, writing on) writes what one process writes. 16 nodes were not tried: the tiny model has 8 heads.

**Nano unchanged:** the same fingerprint of the bits before and after the change (logits and a conversation's tokens, rings of 1 and 4, wires of 4 and 2 bytes and 8 bits; no integer stack, which the tiny Nemotron does not admit). A first comparison shared one build folder between the two copies and proved nothing; it was repeated with two. 353 tests of `mesh-engine` and `mesh-model` and 174 of `mesh-peer` pass.

**What failed first:** a bound of my own on the first 8 positions of the running-free logits (1e-4) read 1.1e-4 on two nodes; it was replaced by the comparison layer by layer on the same input, which is the one that finds a fault in the split.

**Not done:** the 8-bit wire and the integer kernels with Qwen, bundles, the node program, the real widths (step 4), speed.

## A small local check before step 4 (2026-11-28)

The owner asked for a small local test first ("do a small test locally"). The real widths with random weights, one layer of each kind ([qwen36-share-check.rs](../../crates/mesh-model/examples/qwen36-share-check.rs), PERF-247): sixteen nodes match one process (7.7e-7 of the largest logit, the same top token 8 of 8); a node holds about 5.4 GB in BF16 (the plan said 5.3); a node's share of a token takes 33 to 51 ms on one fast core and one thread of this laptop (corrected the same day: a first reading of 104 to 123 ms came from slow cores). About 16 ms of it is the experts' router, a plain loop; the code has none of the Nano's kernel work (integer weights, vectorized router, threads, read-ahead), **which the plan's speed figures assume.** Step 4 itself (bundles, node program, sixteen processes, a late node) is not done.

## Speed of a node, first pass (2026-11-28)

The owner's order: speed first, generality later ("ottimizza a stecca"). A node's share of a token went from about 40 ms to 16.3 with the integer shortcut and 22.5 in BF16 on two fast cores of one laptop ([PERF-248](../benchmarks/performance-index.md)): the Nano's router reused, the experts' rows added in place, the Nano's matrix type for the shortcut, the experts shared among threads. **The shortcut's quality on this model is not measured** and is the next gate before any product claim (a cloud run on the real weights, to be asked). The speed figures of "Predicted speed" assume it holds.

## Speed of a node, second pass (2026-11-28)

[PERF-249](../benchmarks/performance-index.md): 15.5 ms a token a node in BF16, 11.6 with the integer shortcut, 9.8 with the head, router and down rows at 7 bits too (compute only, one laptop; 19.6 / 15.6 / 13.8 after 4,096 tokens). The kernels are now close to what the memory allows; **what remains is the network** (steps 4 and 5: a node program and bundles, then the real ring) **and the quality gate** of every shortcut on the real weights.

## Result of step 4, on one PC (2026-11-28)

The owner: "Yes, build it, apply all the optimizations there too". Built: a file per node (`qwen36-ring-bundle`), the node program (`qwen-ring-node`, with the Nano's links, scenarios and conversation and every speed-up on by default), reading ahead during the exchanges. The check ("the rehearsal of the Nano's kit passes") was run with a stand-in of the real widths but four layers and sixteen experts: sixteen processes on Linux, one started late, agree on every token ([PERF-251](../benchmarks/performance-index.md)). **Not done:** a cloud kit for this program (the Nano's runs its own binary), the real model's files. **Found:** reading a prompt costs about as much a token as writing it, about 100 tokens a second of compute alone on one laptop (derived); grouping the rows by expert did not change that ([PERF-252](../benchmarks/performance-index.md)).

## Steps 5 and 6 prepared, not launched (2026-11-28)

The owner: "Yes, prepare it". The kit runs steps 5 and 6 in two launches ([README](../benchmarks/cloud-kit-qwen36/README.md)): the node files and the quality of every shortcut on one machine, then the ring; modeled maximum USD 7.02 and 7.95. Rehearsed on one PC with a stand-in ([PERF-253](../benchmarks/performance-index.md)). Open before the launch: five small files of the revision (ask), an cloud login, the owner's go with the figure. The reference check of two real layers against `transformers` (above, about 1 GB) is not in the kit: that the real weights are read right is judged from the text of the exact scenarios and from the exact ring's own likelihood in the quality check. (Done later, locally, on 2026-12-06: see "Two real layers against the reference code" below.)

## First cloud run (2026-11-28)

[PERF-255](../benchmarks/performance-index.md): the node files are in the persistent bucket; the exact ring on the real weights predicts text far better than chance; the 8-bit wire alone is inside the quality rule; **the integer variants were not measured** (the process ran out of memory areas; fixed, to be rerun with the owner's go). The ring run of step 5 has not been launched.

## Quality of the integer shortcuts and the first ring run (2026-11-28)

[PERF-256](../benchmarks/performance-index.md): all five integer variants are inside the quality rule on 8 texts. [PERF-257](../benchmarks/performance-index.md): on the real ring of 16 Qwen writes 34 to 38 tokens a second with everything on (41.7 with 2 threads a node, one reading), below the 45 to 60 predicted above for no emulated card, and 29 at an emulated 1 Gbit/s with a switch (predicted 30 to 40). The exchange is more than half of a token. The chat answers are coherent.

## The exchange in groups of four (2026-11-28)

[PERF-258](../benchmarks/performance-index.md): built as an option (`--radix 4`), off by default, because the exchange's steps are what Qwen pays for; to be measured on the real ring (with the owner's go) against the butterfly in one run, and its 8-bit bits checked for quality before it becomes a default. Measured the same day: 53.0 tokens a second against 40.9 on the same prompts (PERF-258), with one unexplained stall of 19 s at the first use ([PERF-259](../benchmarks/performance-index.md)). The quality check of its bits was done on 2026-11-29 (PERF-261, inside the rule), and the same day the groups of four became the default of `qwen-ring-node` (the owner); `--radix 2` gives the butterfly.

## The full attention over a long context (2026-11-29)

[PERF-260](../benchmarks/performance-index.md): it was memory-bound on one core of a node. A head's work is now shared among the node's threads (the same bits) and `--cache bf16` halves what is held and read (other bits, off until its quality is measured). On the real ring after 4,000 tokens: 35.2 tokens a second before, 41.1 with the default, 44.5 with the BF16 cache and four attention threads. A prompt pass stalled once for 29 s with datagrams lost (PERF-259). The quality of the groups of four and of the BF16 cache is inside the rule on 8 texts of 384 tokens, alone and together ([PERF-261](../benchmarks/performance-index.md)).

## Reading a long prompt at 1 Gbit/s (2026-11-29)

[PERF-262](../benchmarks/performance-index.md): the owner made 1 Gbit/s the reference. A long prompt is now read in parts, one computing while another's sum travels, and long sums go halved; both give the same bits and are on by default in the node program. Measured locally only; the ring run is to be asked, with the stall hunt. Writing: a guess of the next token read with the one before it was built ([PERF-263](../benchmarks/performance-index.md)); locally it does not pay at the recorded rate of right guesses, and it stays off. Later the same day: the sums of a guessed round in flight together (PERF-266), saving what was read to each node's disk (PERF-265), and 4-bit formats in the quality check (PERF-264).

## Two real layers against the reference code (2026-12-06, roadmap [R6](../roadmap-qwen-product.md#r6-correctness-against-the-original-code))

The owner's yes to a download of about 1 GB by byte ranges (limit 2 GB). Layer 0 (gated delta-net) and layer 3 (full attention) of the pinned checkpoint, with the real sizes, router and 256 experts, became the two layers of a folder; transformers' own code (float32, CPU) and our model read the same numbers. **Harness:** [qwen36-real-layers-reference.py](../benchmarks/qwen36-real-layers-reference.py); **test:** `crates/mesh-model/tests/qwen36_real_layers.rs` (needs the folder, `MESH_QWEN36_REAL_LAYERS`; returns at once without it); **raw results and limits:** [qwen36-real-layers-check.txt](../benchmarks/qwen36-real-layers-check.txt). One Windows laptop, one run of each.

- **Read from the network: 1,189,927,879 bytes** (the index, four shards' headers, 137 MB of the two layers' other tensors, a reduced vocabulary of 4,096 embedding and head rows, and the 96 and 66 experts the 16-token prompt reaches in the two layers, found by running the reference and fetching what it asked for). Eight reads at once ran at about 2.6 MB/s; one at a time about 0.2 MB/s in a first try, stopped. A first version of the script re-read rows one by one (a fault, corrected).
- **Names and dtypes of the real checkpoint:** the names of the full-attention layer (`self_attn.q_proj, k_proj, v_proj, o_proj, q_norm, k_norm`) are in the published index, and the reference loads all of it strictly; **`A_log` and `dt_bias` are BF16** (the tiny model assumed F32), which our loader already reads either way.
- **Result:** on the reference's own input each layer gives the mixer's output, the layer's output and the experts' weights within 2.1e-6, the final norm within 9.5e-6 (largest value 19.5) and the logits within 6.7e-6 (largest 10.2); **the experts every row took (16 rows by 8, both layers) are the reference's, in its order**. Our own stream through both layers stays within 3.8e-5 (final norm) and 3.1e-5 (logits); a read in pieces gives the bits of the whole read on one and four threads and is within 2.6e-5 of the reference's cached read. The bounds, written in the test before the first run (1e-4 relative per layer, 1e-3 and 2e-3 whole), held by two orders of magnitude.
- **Controls:** the same weights with `partial_rotary_factor` 0.5 instead of 0.25, and with `rms_norm_eps` 1e-2 instead of 1e-6, both fail (on the experts chosen). The smallest change the gaps would notice was not measured.
- **Not shown:** the other 38 layers; positions beyond 16 (a delta-net chunk is 64, so the chunk boundary and rope at large positions are checked on the tiny random model only); large hidden values of deep layers (the largest after two layers is 1.23); the draft head, the vision tower; the integer and 4-bit variants (this is the float32 exact path). **Update 2026-12-07:** the comparison of all 40 layers was then run on a cloud machine (one 32 vCPU / 256 GiB (AMD EPYC 9R14), 256 GiB; one 16-token prompt): the same experts in every layer and gaps within 2.2e-6 per layer ([PERF-360](../benchmarks/performance-index.md), roadmap R6); of this list the other 38 layers are now checked, the rest stays not shown.

## Rule

The model changes only if step 7 shows the owner that Qwen3.6 does their kind of work better than the Nano at a speed they accept. Until then the Nano stays the product and nothing of it is removed.
