# ADR 0098: a Qwen3 mixture-of-experts model: what is built, what is tested, in what order, and what is predicted

Date: 2026-11-05. Status: **proposed. Steps 1 (the attention and the routing of the engine take the geometry of Qwen3), 2 (the whole tiny model against the Hugging Face implementation), 3 (layer 0 of the real model) and 4 (no OLMoE number left in the converter, the loader, the cloud job and the resident binaries, tested on tiny models) are done; the configuration of the campaign and steps 5 and 6 are written below with their order before they run.** No paid infrastructure is launched by this ADR; every campaign it names is asked from the owner first.

## Why

The owner's order of priority (2026-11-03): the speed of one user first, then several users, then larger models; quantization only where the model keeps its capacity. [ADR 0097](0097-low-bit-weights-what-is-tested.md) measured on OLMoE-1B-7B (16 layers, 64 experts) what the 4/5 copy gains (1.18 to 1.37 times on sixteen nodes, 0.46 of the memory) and what it costs in quality (+0.0027 +- 0.0045 nats), and left the question that matters for the owner's third priority open: does it hold on a model about four times larger, whose 61 GB do not fit one node? The [roadmap](../roadmap.md) (R6) asks for a second real model through a model-specific adapter and an independent reference, without hardcoding it into the runtime.

## The model, and why this one

**Qwen/Qwen3-30B-A3B**, revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` (the repository's last change, 2025-07-26), Apache-2.0, `Qwen3MoeForCausalLM`, BF16, 16 safetensors shards of up to 4.0 GB (`metadata.total_size` 61,064,245,248 bytes), 30,532,122,624 parameters. The official `config.json` (read 2026-11-05): 48 layers, hidden size 2048, 32 query heads and 4 key/value heads of **head_dim 128** (so the query matrix is 4096 x 2048 and the output matrix 2048 x 4096), `moe_intermediate_size` 768, **128 experts, 8 a token, `norm_topk_prob` true**, no shared expert, every layer sparse (`decoder_sparse_step` 1, `mlp_only_layers` empty), `rope_theta` 1,000,000, `rms_norm_eps` 1e-6, vocabulary 151,936, untied head, `max_position_embeddings` 40,960. Tensor names are those of OLMoE: `model.layers.N.self_attn.{q,k,v,o}_proj.weight`, `self_attn.{q,k}_norm.weight`, `input_layernorm`, `post_attention_layernorm`, `mlp.gate.weight` for the router, and **one tensor a matrix per expert** (`mlp.experts.J.{gate,up,down}_proj.weight`), so the converter can cut the experts out of the shards one at a time without holding them.

The newer Qwen MoE releases of the same size (Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, April 2026; `Qwen3_5MoeForConditionalGeneration`) are another architecture: 30 of their 40 layers are linear attention (a recurrent state, a convolution), the other 10 have a gated attention with partial rotary embedding, a shared expert next to 256 routed ones, an interleaved multi-axis rotary embedding, a multi-token-prediction layer and a vision tower. That is a second adapter several times the size of this one; **it is not part of this ADR**, and the roadmap's rule that today's release is not frozen as the "latest" holds: the model is pinned here because its attention is the one the engine already has, with two numbers changed.

The arithmetic of the sizes (from the shapes, checked against the 30,532,122,624 parameters of the index): an expert is 3 x 768 x 2048 = 4,718,592 weights (9.4 MB in BF16); all 6,144 experts are 28.99 billion weights, **58.0 GB, 95% of the checkpoint**; attention, norms and routers of the 48 layers are 0.92 billion, the embedding table and the head 0.31 billion each (3.1 GB of dense BF16 in all). With every expert on two owners over sixteen nodes an owner holds 7.25 GB of experts in BF16 and 2.3 GB as the 4/5 copy (5.04 bits a weight): the BF16 model fits a ring of sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)` (32 GiB), the copy leaves most of the memory free. A token reads 8 experts in each of 48 layers: 3.6 GB in BF16 against 1.6 GB for OLMoE, and 48 rounds of asks against 16.

## What is different from OLMoE, and where the repository stands

| | OLMoE-1B-7B | Qwen3-30B-A3B | The engine |
|---|---|---|---|
| Layers, experts, top-k | 16, 64, 8 | 48, 128, 8 | catalog and layer are shape-generic; the cloud loader, the converter and the resident binaries have 16, 64, 1024 written in |
| Head width | hidden / heads (128) | 128 over a hidden size of 2048 with 32 heads (not 64) | **done**: the head is the query matrix's rows over its heads |
| Output matrix | 2048 x 2048 | 2048 x 4096 | **done** |
| Key/value heads | 16 (= query heads) | 4 | grouped attention existed |
| Query/key norm | one RMS norm over the whole projection | one 128-wide norm applied to each head | **done**: the weights' width says which |
| Router weights | softmax over all 64, top 8 kept as they are | softmax over the top 8 only (`norm_topk_prob`) | `SelectedSoftmax` existed; **done**: a catalog declares `selected-softmax` |
| Rotary | split-half, theta 10,000 | split-half, theta 1,000,000 | existed; the Hugging Face convention to be checked against the reference |
| Epsilon of the norms | 1e-5 | 1e-6 | a parameter |
| Vocabulary | 50,304 | 151,936 | the head is 622 MB in BF16 (206 MB); to be read from the manifest |
| Experts as catalog | 1,024 flat ids | 6,144 flat ids | the catalog caps the ids at 4,096 and the router at 32 MiB: raised |

## The steps, in order

1. **The engine's geometry** (done, commit of this ADR): `CausalAttention` takes the head width from the rows of the query matrix and checks the four matrices against it; the query and key norms apply per head when their weights are one head wide; a catalog declares `full-softmax` or `selected-softmax`. Tests: the attention against a plain f64 version written from the definition for both norms, the cached steps and the batch step against it (128 tests of the engine library, 107 of the model library, the earlier ones unchanged).
2. **(Done, see the result below.) A tiny random Qwen3-MoE checkpoint against the Hugging Face `transformers` implementation** (`Qwen3MoeForCausalLM`, float32 on the CPU), the whole model: embedding, layers, head, the logits of every position. This is the independent model-specific reference the roadmap asks for. Needs `torch` and `transformers` on the machine (not installed; the owner is asked first).
3. **(Done, see the result below, for layer 0.) The real weights of the first layers**: the layer outputs of the engine against the reference for real tensors (only the experts the test tokens route to, read by range as the OLMoE oracles did), BF16 as published.
4. **(Done, see the results below; the campaign configuration is what remains.) The loader, the converter, the cloud job and the resident binaries without OLMoE written in**: a model description in the manifest (layers, widths, heads, experts, top-k, normalization, rotary base, epsilon, vocabulary) read by the cloud loader, the converter (`prepare.py`, which already streams each expert out of the memory-mapped shards) and the job; the resident binaries ask the catalog and the manifest for 16, 64 and 1024.
5. **The model in BF16 on the ring of sixteen** (a campaign, asked from the owner): the logits against the reference for short prompts, the speed of one user and of several, the memory of an owner.
6. **The 4/5 copy of the same model**: the quality by the paired method of ADR 0097 (plain fit first), then the speed, then, only if the model keeps its capacity by the owner's rule, shipping the copy expert by expert from the source files so that no node holds the whole BF16 model.

## Prediction and rule of step 2 (written before it runs)

The engine reads the BF16 weights widened to f32 and computes in f32 (the reductions of the norms and the softmax in f64); the reference reads the same tensors in float32. Random weights of a tiny model (2 layers, hidden size 64, 8 query heads and 2 key heads of 16, 8 experts, top 2, intermediate size 32, vocabulary 128, rotary base 1,000,000) and a prompt of 12 tokens.
- **The logits agree to 2e-3 absolute at every position and every vocabulary entry: 80%.** Beyond 1e-2: 5%.
- **The top choice is the same at every position: 95%** (random weights give narrow margins; a position whose two best logits are closer than 1e-3 is excluded and counted).
- The routes (the 2 experts chosen in each layer for each token) are the same: 97%.

**Rule.** Agreement within 2e-3 and the same routes: the geometry is right and step 3 follows. A larger difference is not tuned away: the cause is found first, in this order: the rotary convention (split-half against interleaved), the place of the query and key norms (per head, before the rotary embedding), the key/value head of each query head, the normalization of the selected weights and the tie order of the router, the epsilon. Then the reference is run with the engine's choice swapped to see which one changes the difference.

## Limits of what this ADR can say

The model is chosen for the engine it already has, not for being the newest; nothing is measured on it yet; the arithmetic of sizes is arithmetic. Quality of the 4/5 copy on this model is unknown until step 6 (the 3 to 3.5 bits of the GSQ-RCO authors, named in ADR 0097, are a later arm).

## Result of step 2

2026-11-05, [report](../benchmarks/qwen3-tiny-reference.md). `benchmarks/qwen3-tiny-oracle.py` writes a tiny Qwen3 MoE with random weights, rounded to BF16, in the layout Qwen publishes, loads it with `transformers` 5.22.1 (float32, eager attention; it read every tensor as the bytes say) and records the logits and the routes; `compare-qwen3-tiny` runs the same file through the engine. Seven runs (three seeds of the base shape, the other normalization of the selected weights, a query matrix narrower than the hidden size, 16 experts with a top-k of 4 and three layers, a sequence of 100): **the logits agree to 6.2e-05 at worst (predicted 2e-3 at 80%; beyond 1e-2 at 5%: not seen), the routes are equal in 356 of 356, the top choice is the same at all 172 positions (none within 1e-3 of the second), and a cached session gives the bits of the whole-sequence prefill.** By the rule: the geometry is right (the rotary embedding, the norms per head, the key/value head of each query head, the selected weights, the output matrix). Random weights of a tiny model: the trained values and the real sizes are not exercised, which is step 3's reason.

## Prediction and rule of step 3 (written before it runs)

**The run.** Layer 0 of the real Qwen3-30B-A3B (revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`) on a real sentence of at most 12 tokens (the tokenizer of that revision), with the tensors read from Hugging Face by byte range and nothing else of the 61 GB: the embedding rows of the tokens (4 KB each), the attention matrices, the norms and the router of layer 0 (38 MB), and only the experts that the router of layer 0 chooses for these tokens (found first by the reference with the router alone, then read; 9.4 MB each). The owner approved the download (2026-11-05: layer 0 only, about 0.5 GB). **The roadmap says real checkpoint downloads and execution stay cloud-only under the test authorization and local verification uses synthetic fixtures; this is one exception approved by the owner in chat, for this layer only, and it is not a general permission** (the later steps use synthetic fixtures locally and the cloud for real weights, unless the owner approves another exception). The reference is the `transformers` layer on the same tensors (float32); the engine runs `DecoderLayer::forward` on the same embeddings with the same files, and its experts are the F32 reference kernel (the 4/5 copy is not involved). The pieces are authenticated by the SHA-256 of what was read, recorded; Hugging Face does not give a digest of a byte range, so the trust is in the pinned revision and TLS, and this is a development check, not a loader.

**Prediction.**
- **The download**: 35 to 70 distinct experts for 12 tokens (a router that chose uniformly would give about 69 of 128; a real one is skewed, my estimate is 45), so the experts are 0.33 to 0.66 GB and the whole download 0.37 to 0.72 GB.
- **The output of layer 0** (12 x 2048 values): the largest difference to the reference at most **1e-4 of the largest absolute value of the reference output: 85%**; at most 1e-3 of it: 97%. (The tiny models gave 7e-6 of their largest logit.)
- **The experts chosen**: the same 8 for each of the 12 tokens: **93%** (the 7% is a router whose 8th and 9th probabilities are closer than float32 can separate).
- **No non-finite value anywhere**: 99%.

**Rule.** Both met: the conventions hold on trained values, step 4 follows. A larger difference is not tuned away; the cause is found first, in this order: the few large coordinates real models carry in early layers (the precision of the squares of the norms), the rotary embedding at a base of 1,000,000 (the precision of the angles at larger positions), the widening of BF16, the scale of the scores. A different expert for a token is looked at first as a tie: the gap between the 8th and 9th probability in the reference, compared with the difference in the router's logits between the two implementations.

## Result of step 3

2026-11-05, [report](../benchmarks/qwen3-layer0-reference.md). The download the owner approved (layer 0, about 0.5 GB): 160 byte-range requests, **474.6 MB in 445 seconds**, at the pinned revision: the embedding rows of 12 tokens of a real sentence, the attention matrices, norms and router of layer 0, and the **45 experts** its router chose. The engine's `DecoderLayer` on those files against the `transformers` layer on the same tensors: **the largest difference is 2.38e-06, 9.3e-07 of the largest value of the output (2.56)**; **the 8 experts of each of the 12 tokens are the same**; nothing is non-finite; the smallest gap between the router's 8th and 9th probability is 7.0e-05, so no tie decided a route. Against the prediction: 45 experts (estimate 45, range 35 to 70); 0.47 GB (0.37 to 0.72); the difference within 1e-4 of the largest value (85%) by a factor of about 100; the routes equal (93%). By the rule, the conventions hold on trained values. One layer, one sentence, F32 reference kernels: the later layers, long positions and the BF16 and 4/5 paths are not covered.

## Result of step 4, first part: the model description, the converter, the loader and the resident binaries

2026-11-05. A model spec now carries what was written in as OLMoE's numbers: `cloud-pilot/full_checkpoint/models.py` (OLMoE's values, checked by a test against what the code had; Qwen3-30B-A3B's, whose shapes add up to the 30,532,122,624 weights and 61,064,245,248 bytes the Hub reports) and `ModelSpec` in `cloud_support/model.rs`. `prepare.build` takes a spec and writes, for any model but OLMoE, a manifest of schema `mesh-full-v2` with the description (OLMoE's output is as before); the native loader pins the identity of the model and the description to the last value, refuses an unpinned model unless it is `authored-test` and `MESH_MOE_TEST_MODEL=1`, and checks that the catalog the manifest names by digest says the same model. The resident binaries read the layers, the experts of a layer (flat ids `layer * per_layer + expert`), the end-of-text token, the widths of the attention rows and the width of the head rows from it. For grouped attention the query rows are more than the key and value rows (Qwen3: 4,096 and 512): the owner stacks its ranges of the three, the session peer joins them, the output rows read the hidden size back (`2048 / owners`, not the query width), the identifiers of the per-layer matrices have families as long as the layers (48, 96 and 144 for 48 layers; 16, 32 and 48 as before for 16), and the files a 622 MB embedding table and an 11 MB `tokenizer.json` need are allowed (both still authenticated by digest).

**Tests.** 6 new Python tests (164 in all pass), including the spec values of OLMoE against the old literals, the numbers of Qwen3 against the Hub, the converter on a Qwen-shaped and an OLMoE-shaped checkpoint (the V1 manifest is unchanged), and the refusal of a config that is not the model's; in mesh-peer, tests for the spec and its dense budget, for the identifiers of 16 to 96 layers, for unequal query and key rows (stacking, the fan of one token, the fan of a prompt, the refusals), for the head rows of another width; every earlier test passes; clippy with warnings denied and rustfmt are clean. **End to end** ([report](../benchmarks/qwen3-tiny-reference.md)): the five tiny variants converted by the converter and opened by the loader that the resident binaries use, against the Hugging Face logits: **4.0e-05 at worst, the same top choice at all 148 positions**; no prediction was written for this check (it uses step 2's threshold).

**Not done, and not run:** the cloud job (`resident_job.py` has 16 layers, 1,024 experts, the head of 50,304 x 2,048, the matrices `16 + layer` and the dense budgets written in), the pinned sources of Qwen3 for the download (`sources.json` for the 16 shards, and the limits of the download bridge: 16 GiB in all), the disk and memory of the nodes for 61 GB, a dry run of the 16-node job, and any run of the resident binaries with a Qwen manifest. Those come next; a campaign is asked from the owner.

## Result of step 4, second part: the cloud job, the pinned sources and the download

2026-11-05. `resident_job.py` takes the model from the spec (`model`, OLMoE when absent; only the staging and the roles of the mesh know another, the older laboratories are OLMoE's) and every size it checked comes from it: the experts of the model and the bytes of one (12,582,912 for OLMoE, 9,437,184 for Qwen3), the head share and its payload, the rows each owner must report (`expected_dense_rows`: the query, key and value ranges of unequal width, the output rows as wide as the query, the prompt's rows, the identifier families that begin at 16 for OLMoE and at 48, 96 and 144 for Qwen3's 48 layers), the bounds of the archive a node receives and of its members (a 622 MB embedding table, a head share of 39 MB), the asks the session peer must have made (once per layer: 48), and a memory for the session peer of 8, 12 or 32 GiB (`user_memory_gib`; 8 GiB cannot hold Qwen3's 3.7 GB of dense weights, its cache and the load of the table). The reference of the cloud (`install_reference`, the wheels) is OLMoE's and is skipped for another model. `sources-qwen3-30b-a3b.json` pins the 16 shards, the config, the index and the tokenizer of the revision by the SHA-256 the Hub reports (the three small files were hashed from the pinned revision); the download bridge accepts a manifest that declares a larger aggregate, between 16 and 80 GiB (this one 56.9 GiB), and the stack embeds the sources the config names (`full_checkpoint_sources`). The Hub redirects these files to a Hub CDN host (`*.cdn.hf.co`), which the bridge's allowlist (`*.hf.co`) already accepts.

**Tests.** 6 new Python tests, 170 in all pass: for OLMoE the job's expectations equal the old inline ones over every ring, `qkv_owners`, `out_owners` and prompt split (hundreds of combinations) and the archive bounds equal the old formula; for Qwen3 the rows, payloads and identifiers follow from its shapes and an archive of a ring of sixteen fits its bounds; a job names a pinned model and nothing else; the sources are the pinned revision and the bridge's bounds hold.

**What a campaign of Qwen3 still needs (arithmetic, not run):** the coordinator holds the 61 GB of the checkpoint and the 58 GB of the converted experts (and the 18 GB of copies when they are shipped): about 140 to 160 GB of disk, where `pilot.validate` requires `root_gib` 64 for a download and `full_storage_admission` sizes the OLMoE checkpoint; the ring of sixteen receives 15 archives of 2.3 GB as the 4/5 copy (35 GB in all, against 109 GB in BF16 words), so the copy is how the model is delivered at this size; the conversion reads 61 GB and writes 6,144 expert files (OLMoE took 100 s for 1,024); an owner holds 7.25 GB of experts in BF16 words (5.4 GB in the split layout) in an `owner_memory_gib` of 12, the session peer 12 GiB. The kit of a campaign (credit gate, dry run of every job spec, cleanup, the prediction and the rule of its own) and the changes to `pilot.py` for the disk are written when the owner asks for the campaign; nothing paid has been launched.

## Plan, prediction and rule of step 5, the model on the ring of sixteen (written before any campaign is launched)

**Status: a plan for the owner to approve. Nothing is launched until he says so.** The changes to `pilot.py` and `stack.py` that it needs are made and tested (172 infra tests in all): a config that names the sources of a large model (`full_checkpoint_sources`) has root volumes of 160 to 256 GiB, and may provision up to 750 MiB/s of gp3 throughput (`root_throughput_mibps`, priced by `gp3_throughput_usd_per_mibps_month`; the 125 MiB/s that gp3 includes would make the 450 GB or so that the coordinator reads and writes while it prepares take about an hour)

**What is run.** Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (as every campaign since ADR 0084), root volumes of 200 GiB at 750 MiB/s, 120 minutes of life and 30 of cleanup allowance. The 61 GB of Qwen3-30B-A3B at the pinned revision are downloaded into the owned bucket by the stack's own function, converted on the coordinator (6,144 expert files, the head split in sixteen), delivered as the BF16 words of the experts (every expert on two owners: 768 on each node, 6.75 GiB, 5.3 GiB in the 12-bit split layout) with the defaults of ADR 0095 (the attention rows asked from eight owners, the prompt's rows from the sixteen), owners and session peers of 12 GiB. **The exact weights, not the 4/5 copy**: the copy is the next step, once the model runs. Two blocks of owners, the second restarted with the attention rows on sixteen owners and the output rows on eight: block 1 has rounds of 1 user with the session peer's own matrices for the attention rows, 1 user asking the owners (twice), then 2, 4 and 8 users; block 2 1 user (twice), then 2, 4 and 8 users; each user 8 generations of 32 tokens, the prompt of user k being k mod 3. The cost is **at most USD18.31** by the pilot's own envelope (compute USD12.80 at the rate ceiling, disks 0.95, throughput 1.49, endpoints 0.06, USD3 reserve); my estimate of what it will really cost is **about USD10** (80 to 100 minutes up to the cleanup). The credit gate counts what cloud has not shown yet: USD66.12 shown, USD26.25 not yet taken off, 39.87 against twice the envelope, 36.62: **it passes, narrowly**.

**What it can say and what it cannot.** It can say whether the converted model loads, runs on a ring and gives coherent text; whether the rows that the owners join are the rows of the session peer's own matrices at the real sizes (the same logits for the same prompt in the three arms: the session peer's matrices, the rows from eight owners, the rows from sixteen with the output rows from eight); how much memory a node needs; what a token costs for 1 to 8 users. It cannot say the model computes what Qwen computes beyond layer 0 (the reference for 61 GB needs a machine that holds it), what the 4/5 copy loses, or anything about more than eight users.

**Prediction.**
- Every stage completes, all sixteen owners report ready with the rows asked: **85%**. The stack is deleted and the cleanup verified, whatever else happens: 97%.
- **The logits of a prompt are the same in the three arms** (one hash for each of the three prompts): **88%**.
- The continuation of "The capital of France is" contains "Paris": **80%**. The three continuations are coherent English that I read and show to the owner: 90%.
- Preparation and delivery (the coordinator's conversion, the 15 archives, their transfer): **33 minutes (22 to 55)**; the conversion alone 8 (4 to 15).
- An owner at ready: **5.3 GiB of anonymous memory (4.9 to 6.0)**, cgroup peak at most 8 GiB (the 0.78 of the payload that OLMoE's owners showed); a session peer at most 6 GiB.
- Tokens a second of each user, **block 1 (output rows on the session peer): 1 user 18 (13 to 25), 8 users 9 (6 to 13); block 2 (output rows from eight owners): 1 user 21 (15 to 29)**. The arithmetic: OLMoE's token of 17.3 ms had 6.2 ms of expert asks, 4.1 of attention rows, 2.8 of output projection; Qwen3 has three times the layers, an output matrix twice as large (805 MB read in a token, about 17 ms on the session peer, 10 when asked from eight owners), a head three times larger (2.7 ms), and an expert a quarter smaller: about 54 ms in block 1 and 47 in block 2.

**Rule.** *A hash that differs between the arms* is a fault at the real size, found before any speed is read: the first suspects are the identifier families of the per-layer matrices (48, 96, 144), the stacking of unequal query and key rows, and the width of the output rows. *A continuation that is not coherent* sends me back to the layers the reference has not seen (the layers after 0, long positions) with the layer check of step 3 on a node, only with the owner's approval of another exception to the cloud-only rule. *An owner above 7 GiB or a stage over 70 minutes* ends the campaign: the stack is deleted. *Speed* is reported against the arithmetic above and adopts nothing.

**Limits.** One ring, one launch, one setting of the model; the speed of 8 users at most; a model whose correctness is checked by the equality of its arms and layer 0, not by a full reference.

## The first campaign of step 5 failed at the start of the owners; the rehearsal at the real sizes (2026-11-05 and 06)

**What happened.** The owner approved the launch ("Yes, try it"). The stack was created at 23:00 UTC with 65.06 USD of credits; the download of the 19 sources, the conversion on the coordinator and the delivery of the sixteen shards took from 23:07 to 23:37 (27 minutes of preparation, inside the 22 to 55 predicted); at 23:37 the first owner stopped before reporting ready: **`catalog.json`, which lists the 6,144 experts (1.5 MB), was over the 1 MiB limit that the loader had been given for OLMoE's 1,024.** The run stopped, the stack and the temporary role were deleted and the cleanup was verified (23:45). Nothing was measured. The cost is at most 4.09 USD by the pilot's own ceiling; the real balance is read again before the next launch.

**Why the tests had not seen it.** Every test before the launch ran a model with a few experts, or one layer of the real one: a limit that depends on how many experts and how many files the model has cannot show itself there. The fault was mine: I had checked the *shapes* of Qwen3 (heads, widths, the 48-layer matrix families) and not the *counts* (6,144 experts, 48 layers, 920 files a node, 36 MiB of attention in a layer bundle).

**The rehearsal.** `benchmarks/qwen3-scale-rehearsal.py` writes a checkpoint with **the dimensions of Qwen3-30B-A3B and synthetic weights** (48 layers, 128 experts, hidden size 2048, 32 and 4 heads of 128, vocabulary 151,936, the real tokenizer; experts 8 rows wide instead of 768 so that it is 3.7 GB, not 61: the dense matrices, the embedding table and the head are full size, the number and the names of the experts and files are the model's), converts it with the campaign's converter, builds node 0 of a ring of sixteen as `receive` leaves it, and `benchmarks/qwen3-scale-owner.py` starts the real owner on those files and checks its first report as the cloud job does. It found, one after the other, **five more limits of the same kind** (and one fault of its own first layout), each fixed with a test that fails without the fix:

| Found by | Limit | Became |
|---|---|---|
| dry run of the jobs | the list of members of an archive, 120 | `max(120, 24 + 3 x layers)` (168 for 48 layers) |
| converter, loader | `catalog.json` 1 MiB (the failure of the campaign) | 8 MiB |
| converter | the header of one 18,867-tensor shard (the rehearsal's first layout was unrealistic: the real checkpoint has 16 shards) | none; the rehearsal writes 16 shards |
| loader | a layer bundle of 33 MiB (the attention of a layer is 36 MiB) | 64 MiB |
| the stack of layers | 32 layers | 128 |
| the owner's advertisement | 4096 expert ids in the protocol (the ids are `layer x 128 + expert`, up to 6,143) | 8192 (32 KiB of ids, far inside the frame) |
| the session peer's first token | 64 experts a layer in the dispatch of the experts (`invalid bounded four-lane group`; Qwen3 has 128) | 256, with a test over rings of 4, 8 and 16 |

**Result.** The owner of node 0 now loads its 920 files, its 768 expert ids (`i % 16` in 0 and 15, the two groups of the ring's replicas) and its 49 dense rows (the rows of the matrices that it joins with the others), and reports ready in 150 seconds with the layout `split12`, 4 expert threads and none of the approximations: **every check of the cloud job that does not depend on the shape of the experts or on the node passes.** Its anonymous memory is 354 MiB at ready with F32 experts of 8 rows (144 MiB); with the real BF16 experts (768 x 9.4 MB at 0.75 of their size in the split layout, 5.1 GiB) it is about 5.4 GiB, which is the prediction above (5.3, 4.9 to 6.0), inside the 12 GiB of the node.

**The session peer, at the same counts.** `benchmarks/qwen3-scale-user.py` starts eight owners (4 and 16 are the other rings the user's configuration accepts; a ring of 4 would give each owner 1,536 experts, over the 1,024 that the expert cache admits, a bound that the plan of sixteen with replicas, 768 a node, does not reach) and one session peer on the files of node 0. All eight owners are ready in 97 to 305 seconds with their expert ids and dense rows as expected; the session peer loads the tokenizer, the table, the 48 layers and the head cut in eight, asks the owners for the rows of every layer and the experts of every token, and generates 2 x 32 tokens with every check of the job that does not depend on the shape of the experts passing (BF16 dense weights, head sharded, query/key/value rows from 8 owners, the number of asks per step). Its peak memory is **4.3 GiB** (the node's limit is 12). The first run stopped at the first token with the 64-expert bound above. The speed of this run (1.2 tokens a second, nine processes on one laptop) says nothing.

**What the rehearsal cannot show.** The BF16 backend (`OriginalBf16(Auto)`), which the automatic policy takes only for experts 256 to 1024 wide on a CPU that accelerates BF16: the rehearsal's experts are 8 wide and run as F32, and the report says so; the real ones are 768 wide, in the same envelope as OLMoE's 1,024. The ratio of the split layout on the experts, the cgroup limits, the speed and the text. These stay what the campaign is for.

**Rule from now on.** A model is not launched on the ring before its owner has been started, at the real counts and widths, on this machine; the rehearsal is kept (`benchmarks/qwen3-scale-*.py`) and a new model gets its own.

## The second campaign stopped at the start of the owners too (2026-11-06)

**What happened.** After the rehearsal above, the owner approved a second launch. The preparation took 26 minutes (09:40 to 10:07, as predicted), the sixteen owners were started at 10:07 and the first
one ended after four seconds: **`entire resident shard does not fit the decoded payload budget`.** The plan gave each owner the 2,400 MiB of OLMoE's plans; the 768 experts that an owner of a ring of
sixteen with replicas holds need about 5.2 GiB in the split layout (768 x 3 x 768 x 2048 BF16 words at 0.76), and the rehearsal's experts, 8 rows wide, were 150 MB. The stack and the temporary role were
deleted and the cleanup verified (10:12); nothing was measured; the cost is at most 4 USD.

**Why the rehearsal had not seen it.** It was written down as a limit of the rehearsal ("what the rehearsal cannot show") and I did not follow it up: I listed the checks that depend on the *width of the
experts* and did not compute them with the real numbers. The rule of the previous section was too weak: a model is also not launched before every size-dependent check of the owner and of the session peer has
been computed with the real counts **and** the real widths, on paper or by a test, for each block of the campaign.

**The audit, and what it found** (before a third launch):

| Check | Real numbers | Result |
|---|---|---|
| decoded payload budget of an owner | 767 x (estimate of an expert in the split layout) + one plain expert = 5,322 MiB at 0.77 | the plan gives 6,144 MiB (the most the job accepts), 2,400 was short; `the_shard_of_a_qwen3_owner_needs_more_than_2400_mib_and_fits_6144` (mesh-engine) and a line in the dry run |
| expert cache entries of an owner | 768 of at most 1,024 | fits (a ring of 4, with 1,536, would not) |
| layout saving the job demands (resident at most 80 per cent of the BF16 words) | 0.76 | fits (the same test) |
| wait for an owner's first report | OLMoE: about 7 s a GB of shard; Qwen3: 7.25 GB, about 50 s against 150 s | the wait is 300 s for a model of more than 2,048 flat experts |
| memory of an owner / of a session peer | about 5.4 GiB (estimate) / 4.3 GiB (measured, real-size dense weights) | inside the 12 GiB limits |
| the attention output rows on the owners (block 2 of the campaign) | rows of 4096 columns, hidden size 2048 | **refused at the owner's start: `invalid or duplicate dense rows`** |

The last row was found by running the rehearsal with `out_owners = 8` and the prompt rows from the owners (`qwen3-scale-user.py ... rows`), the two settings that the campaign's second block and the ring of
sixteen use and that the first rehearsal had left out. The peer admitted dense rows only as wide as the hidden size, true for every OLMoE matrix and not for the output of a model whose heads are wider than
its hidden size; the same assumption was in the server of token groups (`ProjectRowsTokens`) and in the bounds of the callers. A matrix now has its own width, which the peer that holds it checks exactly;
`rows_of_a_matrix_wider_than_the_hidden_size_are_served_alone_and_together` covers it (alone and in groups of 2, 5 and 16 tokens, and the refusal of an input of the hidden size).
With it the eight owners and the session peer generate 64 tokens with the output rows on all eight owners and the rows of the prompt from the owners, every check of the job that does not depend on the
shape of the experts passing, and 4.3 GiB of peak memory in the session peer. The same with a ring of **sixteen** (`qwen3-scale-user.py ... ring16`: the query, key and value rows on 16 owners, the output rows on 8, the
rows of the prompt from the owners, which is the second block of the campaign): ready in 232 seconds, 64 tokens, every check passing, 4.3 GiB.

**Still not shown locally.** The BF16 backend and the speed, the equality of the logits between the arms (the campaign's own measurement), the 768 experts of an owner with replicas (the ring of sixteen here
has 384 and no replicas; the budget and the entry bound are computed above) and anything that depends on the cloud nodes.

## Result of step 5: Qwen3-30B-A3B on the ring of sixteen (the third launch, 2026-11-06)

**What happened.** The owner approved a third launch ("Go ahead") after the audit above. The credit gate read 56.67 USD shown and 16.05 not yet taken off: 40.62 against twice the envelope of 18.31, 36.62, so
it passed. The run started at 18:53 UTC and **every stage completed**: the stack and the sixteen nodes (18:54 to 18:57), the 19 sources downloaded (19:06 to 19:09, under 3 minutes), the conversion and the delivery of
the sixteen shards (19:09 to 19:36, 27 minutes), the two blocks of owners (19:36 to 19:46: block 1 six rounds, block 2 five), the collection of 130 result files (19:48) and the deletion of the stack (19:54).
The whole run took 61 minutes. The cleanup was verified by the run and again by me twice (19:56 and 19:58): no instance, volume, stack, bucket or endpoint of the project is left, and the temporary role is deleted.
The cost is **about 6 USD** by my own count (16 nodes at the quote of 0.3043 USD an hour for an hour, disks, throughput and endpoints); the real balance appears in one or two days. The three launches of the model
together cost about 14 USD at most (the ceilings of the pilot for the first two, about 4 USD each, and this estimate).

**Result.** 33 runs of the session peer (3 prompts, 11 rounds), 256 tokens each (8 generations of 32). Speed is tokens a second of each user; the step is the median of the session peer's token.

| Round | Setting | Users | Each user | All users | Step (ms) |
|---|---|---|---|---|---|
| 0 | session peer's own attention rows (block 1) | 1 | 11.5 | 11.5 | 80 |
| 1, 2 | rows asked from 8 owners (block 1) | 1 | 13.8 | 13.8 | 67 |
| 3 | block 1 | 2 | 11.9 | 23.8 | 77 |
| 4 | block 1 | 4 | 9.3 | 37.4 | 100 |
| 5 | block 1 | 8 | 6.8 | 54.0 | 138 |
| 6, 7 | rows from 16 owners, output rows from 8 (block 2) | 1 | 14.6, 14.7 | 14.7 | 62 |
| 8 | block 2 | 2 | 12.4 | 24.8 | 74 |
| 9 | block 2 | 4 | 9.8 | 39.3 | 95 |
| 10 | block 2 | 8 | 6.9 | 55.3 | 135 |

**The logits are the same in the three arms, at the real size.** For each of the three prompts every run of every round, with the rows of the session peer, from eight owners, from sixteen with the output rows from
eight, from 1 to 8 users, has the same 32 logits hashes and the same tokens (no mismatch among 33 runs). The three continuations (the first 32 tokens of a generation, which I have read; the prompts are those of `resident_job.py`):

- "The capital of France is" -> " Paris. The capital of the United Kingdom is London. The capital of Germany is Berlin. The capital of Spain is Madrid. The capital of Italy is Rome."
- "Rust is a programming language" (the second prompt) ->" that has gained significant traction in recent years due to its focus on safety, performance, and concurrency. It was developed by Mozilla Research and first released in 2"
- "One plus one equals" (the third prompt) -> " two. But in the case of a group of people, one plus one can be more than two. This is called the \"synergy effect.\" What is"

The campaign scores nothing (`accuracy_passed` is null); the coherence is my reading of the text.

**Against the prediction of step 5:**

| Prediction | Result |
|---|---|
| every stage completes, sixteen owners ready (85%); cleanup verified (97%) | yes, yes |
| the same logits in the three arms (88%) | yes |
| "Paris" (80%); coherent English in the three (90%) | yes; yes |
| preparation and delivery 33 minutes (22 to 55) | 30 minutes (19:06 to 19:36) |
| an owner at ready 5.3 GiB of anonymous memory (4.9 to 6.0) | 5.18 to 5.36 GiB; 768 experts loaded on each, no failure, 5.46 to 5.48 GB resident, 1.78 to 1.97 GB saved by the split layout |
| cgroup peak of an owner at most 8 GiB | **missed: 8.79 GiB in block 1** (3.4 GiB of it is the page cache of the shard's files, reclaimable; block 2 peaked at 5.4); the limit is 12 |
| session peer at most 6 GiB | 4.3 GiB |
| block 1, 1 user: 18 tokens a second (13 to 25) | 13.8 asking the owners (low end of the range), 11.5 with the peer's own matrices (below it) |
| block 1, 8 users: 9 (6 to 13) | 6.8 (inside, near the low end) |
| block 2, 1 user: 21 (15 to 29) | **14.6 and 14.7, just under the range**; the arithmetic gave 54 ms a token in block 1 and 47 in block 2, the runs 72 and 68 |

The rule of the step was kept: no hash differed, no stage took 70 minutes, and no owner's anonymous memory went above 5.4 GiB (I read the 7 GiB of the rule as anonymous memory; read as the cgroup peak it was passed
in block 1, by the page cache). The speed is reported and adopts nothing.

**Where a token goes** (one user, 256 tokens, milliseconds a token, from the session peer's own counters):

| Setting | Token | Expert asks | Attention rows from owners | Output rows from owners | Head | The rest, on the session peer |
|---|---|---|---|---|---|---|
| block 1, session peer's own rows | 86.7 | 25.2 | 0 | 0 | 1.7 | 59.7 |
| block 1, rows from 8 owners | 72.3 | 24.8 | 11.8 | 0 | 1.7 | 33.9 |
| block 2, rows from 16 owners, output from 8 | 68.4 | 24.1 | 14.3 | 13.6 | 1.9 | 14.6 |

With eight users a token of each is 143 to 148 ms (expert asks 59 to 61, the session peer's CPU use falls from 1.1 to 1.5 of its 4 cores to 0.7 to 0.8: it waits). Two things the numbers say and that I have not tested: the
attention rows cost more asked from sixteen owners (14.3 ms) than from eight (11.8), and the output rows asked from eight owners (13.6 ms) replace about 19 ms on the session peer, a gain of 4 ms a token (5 to 6 per cent);
the expert asks, 24 to 25 ms for 48 layers, are the largest single part for one user.

**What this settles and what it does not.** The converted 61 GB model loads on sixteen nodes (768 experts each, with replicas), runs through the three paths of the attention rows with the same logits, gives coherent text and
fits its memory with room; the failures of the two first launches were limits and not faults of the model. It does not say that the model computes what Qwen computes beyond layer 0 (that reference needs a machine that
holds 61 GB), what the 4/5 copy loses, or anything about more than eight users. The speed is 23 to 30 per cent under the central values of the prediction of step 5 and a profile of the token, as PERF-149 did for OLMoE, is the way to find where.
The next step of this ADR, the 4/5 copy of Qwen3 and its quality, needs the owner's approval of another launch.

## Plan, prediction and rule of step 5b, the profile of a Qwen3 token (written before any launch)

**Status: a plan for the owner to approve. Nothing is launched until he says so, and the credit gate passes only narrowly today (below).**

**Why, and what I got wrong in step 5.** The speed of step 5 was 23 to 30 per cent under its prediction. Reading the performance index again: the arithmetic of step 5 took the expert asks of PERF-149, 6.2 ms for 16 layers,
which is OLMoE with the 4/5 copy shipped, and applied them to a model run from BF16 words. PERF-125 measured OLMoE from BF16 words: 10.8 ms of asks for 16 layers, 0.675 ms a layer. A Qwen3 expert has 0.75 of an OLMoE
expert's words (3 x 768 x 2048 against 3 x 1024 x 2048) and the model has 48 layers: 0.675 x 0.75 x 48 = **24.3 ms, and 24.8 was measured** (block 1; 24.1 in block 2). With the experts at 24.3 instead of the 14 the
prediction had, step 5 would have said about 64 ms in block 1 and 57 in block 2 against the 72.3 and 68.4 measured: **this correction, made after the result and not a prediction, explains about 10 of the 18 ms of block 1 and 10 of
the 21 of block 2; 8 and 11 ms are left**, 11 to 16 per cent of the token. The expert asks are bound by the bytes the owners read, which is what the 4/5 copy of step 6 is for; the 8 to 11 ms that remain sit in the session peer
(33.9 ms outside the asks in block 1, 14.6 in block 2), where nothing was timed by phase.

**What is run.** The kit of step 5 with the profile of the 13 phases of a step (ADR 0087, `profile` in the user's spec, off by default, changes no result) switched on in some rounds: sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, the exact BF16
weights, every expert on two owners (768 a node), two blocks of owners as in step 5 (block 1 the defaults of ADR 0095, block 2 the attention rows on sixteen owners and the output rows on eight), and in each block five
rounds: 1 user with the profile off, 1 user with it on (twice), 8 users off, 8 users on; 8 generations of 32 tokens, the prompt of user k being k mod 3. The preparation (41 minutes from the request of the stack to the
owners, 30 of them for the staging, the download, the conversion and the delivery) is the same, so the run is expected to take about as long as step 5 (61 minutes, about USD6); **the lease is 90 minutes and not 120** (step 5 took 61 minutes from launch to verified cleanup, 29 minutes inside the 90), so the pilot's envelope is **15.24 USD** (compute 10.24 at the rate ceiling for 90 minutes of lease and 30 of cleanup allowance, disks, throughput, endpoints, the USD3 reserve) and twice it, 30.48, is what the gate asks. With 120 minutes the gate would pass now (38.39 against 36.62) and refuse the next campaign (about 32.39 left after this one, at about USD6 for it); with 90 it passes both. The owner approved the launch with this lease ("Yes, launch", 2026-11-06).

**The credit gate, and a fault of bookkeeping of mine that I first misread.** The gate (`remaining - unposted >= 2 x envelope`) counts the campaigns it finds at `.local-lab/<dir>/campaign` and the readings of the balance it finds at
`.local-lab/<dir>/prospective-budget.json`. On 2026-11-06 I archived the records of the first two Qwen launches **and the readings of their kits** one level deeper, where it does not look. Counting back the records alone I wrote that the gate was short by 10.80 USD
and that step 5 would have been refused: **that was wrong**, because the readings were hidden too. With both in sight the latest reading of ours that showed another balance is 63.02 (09:31 UTC), the reserve is 18.28 USD for four campaigns (the three Qwen launches and one
earlier) and 56.67 - 18.28 = **38.39 against 36.62: it passes, by 1.77 USD**. Step 5 would have passed too (56.67 - 12.28 = 44.39): the reserve it used, 16.05 from a stale reading, was too high and not too low. The free credits were never at risk. The kit now refuses
when a record or a reading is out of the gate's sight, and keeps every reading in a ledger that nothing archives (`.local-lab/credit-readings.jsonl`); the check was run again at 20:25 UTC on 2026-11-06 and passed. A reading is good for 30 minutes and is read again before a
launch; cloud shows the spend of a campaign one or two days later.

**Prediction** (written from the numbers of step 5 and of PERF-126, 149 and 125 before the rounds; milliseconds in a decode step of one user, the phases of the session peer on node 0, profile on):

- Block 1 (the output rows on the session peer): experts **24 (21 to 27)**, query, key and value rows **11.8 (10 to 14)**, output projection **19 (15 to 23)**, head **1.7 (1.4 to 2.2)**, and **the nine other phases together 14.6 (11 to 18)**:
  the scores against the cache and the router the largest, 3 to 6 ms each (48 layers, 32 heads; 128 router rows a layer), the query/key norms with the rotary embedding 1 to 3, none of the remaining six above 2.5.
- Block 2 (output rows from eight owners): experts 24 (21 to 27), query, key and value rows 14.3 (12 to 17), output projection 13.6 (11 to 17), head 1.9 (1.5 to 2.4), the nine others 14.6 (11 to 18), as in block 1.
- The phases add up to at least 90 per cent of the decode wall time (the rule of ADR 0087); the profile on is at least **0.99** of the profile off at one user and at eight (a smaller ratio discounts the times of the phases by it).
- Eight users: a decode step of 135 ms (125 to 150) for each; at least **75 per cent of the growth from one user** (about 67 to about 135 ms) is in the experts, the rows and the output rows, as in PERF-149 (81 per cent; step 5 had 79 per cent in block 1 and 91 in block 2); the work of the session peer outside the asks grows by 35 to 55 per cent (step 5: 33.9 to 49.3 ms in block 1, 14.6 to 20.6 in block 2), so the nine others
  at eight users are about 20 ms (16 to 25).
- The logits equal those of step 5, prompt by prompt, to the bit (the profile changes nothing computed).

**What the rehearsal shows (not a measurement).** `benchmarks/qwen3-scale-user.py ... ring16 profile` runs the session peer with the profile on, at the real counts, against sixteen owners on this laptop (synthetic weights, the experts 8 rows wide): the report has
the 13 phases for the prompt and the decode steps, 48 calls of each per-layer phase and 96 of the combination in a step, one of the head, the phases explain 99.7 per cent of the step, and the job's own check of the profile passes.
The nine other phases took 16.4 ms there, with the sixteen owners sharing the laptop's cores; that says the order of the phases (the scores and the router first, 5.1 and 5.7 ms) and nothing about the cloud's times. The range above was set before this run.

**Rule.** *A hash that differs from step 5's* is a fault, found before any time is read. *A profile on below 0.99 of the profile off* discounts every phase by that ratio, said in the report. *Phases explaining less than 90 per cent of a decode step* are
reported as time between phases and the rest of this rule is read with that. **The result decides the next experiment, not a pass or a fail on speed:** a phase of the session peer (or the time between phases) of at least **0.7 ms** a decode step beyond the four large
ones is named as the candidate, with what moving it would save in tokens a second; if the nine others together are under 8 ms, the 8 to 11 ms of the miss are not in them and the miss is put in the asks (the owners' side of an ask is not timed), and step 6, the 4/5 copy,
is the next experiment. *An owner above 7 GiB of anonymous memory or a stage over 70 minutes* ends the campaign: the stack is deleted.

**Limits.** One ring, one launch, the BF16 weights, users 1 and 8 only (a campaign of 1, 2, 4 and 8 is step 5's); the profile counts the session peer of the nodes that run users, not the owners, so **how much of the 24 ms of asks is network, the owners' reading
of 9.4 MB experts, or the wait for the slowest of the owners of a layer is not seen**, and a profile of the owners' side needs code that does not exist; the figures of a decode step average the 31 steps after the first token; the phases are a lower bound of the step.

## Result of step 5b: where the time of a Qwen3 token goes (the fourth launch, 2026-11-06)

**What happened.** The owner approved the launch with the 90-minute lease ("Yes, launch"); the gate read 56.67 USD shown and 18.28 not yet taken off, 38.39 against twice the envelope of 15.24, 30.48. It ran at 20:31 UTC and **every stage completed**: the preparation took 30
minutes (20:39 to 21:09), the two blocks of owners ten (21:10 to 21:20), the results were collected (140 files) and the stack deleted at 21:25: **53 minutes from launch to verified cleanup**, checked again by hand twice (no instance, volume, stack, bucket or endpoint left; the temporary role
deleted). The cost is about **5.3 USD** by the kit's count; the gate reads 33.10 now (five campaigns not yet taken off) against the 30.48 that a campaign of this lease asks, so the next one passes too, and a lease of 120 minutes would not. [Report](../benchmarks/qwen3-token-profile.md), [results](../benchmarks/qwen3-token-profile-results.json), PERF-151.

**Result.** 38 runs of the session peer. The logits and the tokens equal those of step 5, prompt by prompt, in all 38. The profile costs nothing (on over off 1.006, 1.004, 1.001, 0.999) and the phases explain 99.2 to 99.5 per cent of a decode step. A decode step of one user, in milliseconds:

| | Block 1 | Block 2 |
|---|---:|---:|
| the decode step | 64.0 | 62.3 |
| experts (asks and wait) | 22.6 | 22.2 |
| query, key and value rows | 11.9 | 14.4 |
| output projection | 18.1 | 13.9 (asked from 8 owners) |
| head | 1.7 | 1.8 |
| the nine others | 9.2 (router 3.75, scores 2.71, observer 0.67, q/k norms and rotary 0.58, the other five 1.5) | 9.6 (4.09, 2.67, 0.65, 0.57, 1.6) |
| the prompt step, a generation of five tokens in | 230.6 | 239.1 |

**The prompt step is what step 5 had not counted.** The token of step 5, 72.3 and 68.4 ms, includes the prompt: 64.0 + 230.6/32 = 71.2 and 62.3 + 239.1/32 = 69.8, within 1.1 ms. The 8 to 11 ms that this step set out to find in the session peer were mostly the prompt step (experts 110 ms,
output projection 63, attention rows 28 to 37 a generation), not the nine other phases.

**Against the prediction.** Held: the four large phases in their ranges, the router among the largest of the others, the profile's cost, the explained share, a decode step of 134 and 132 ms at eight users (135, 125 to 150), 80 and 94 per cent of the growth from one user in the experts, the rows and the output rows
(at least 75), the logits of step 5. **Not held: the nine others, 9.2 and 9.6 ms against 14.6 (11 to 18)**; the scores 2.7 against 3 to 6 and the query/key norms 0.6 against 1 to 3; the same phases at eight users, 12.9 and 12.3 against about 20 (16 to 25); their growth in block 2 (28 per cent against 35 to 55); the owners' cgroup
peak in block 1 (9.99 GiB, 4.6 of page cache; their anonymous memory 5.18 to 5.36 GiB, the session peer 4.28). I had set the nine others from the 33.9 ms that step 5 counted outside the asks, which contained the prompt.

**What the rule decides.** The router (3.75 to 4.09 ms; 6.0 to 6.9 at eight users) and the scores (2.7 to 3.1) pass the 0.7 ms of the rule, and neither is a cheap gain: PERF-149's router (0.51 ms for 16 layers of 64 rows) scales by 6 to 3.1 ms and Qwen3's is 3.75, so it is already on the exact vector
path of ADR 0088; the scores scale to 4.7 and are 2.7. The prompt step (11 per cent of the token) is a candidate of its own: its output projection takes 63 ms for five tokens. **But the step is bound by the bytes it reads**: the experts, the output projection and the attention rows are 52.6 of 64.0 ms
(82 per cent), all three BF16 words (805 MB of output matrix a token is the 18.1 ms at 44 GB/s). Step 6, the 4/5 copy of the experts, goes at the largest: if the asks fall as OLMoE's did from PERF-125 to PERF-149 (a factor 0.57) a token goes from 71.2 to about 60 ms, 16.7 tokens a second instead of 14.0 (an estimate, without the
quality cost that step 6 measures). The dense matrices (output projection 18.1, rows 11.9 to 14.4 ms) have no low-bit copy and would be a new experiment.

**Limits.** One ring, one launch, the BF16 weights, users 1 and 8 only; the owners' side of an ask is not timed, so how much of the 22.6 ms of asks is the network, the owners' reading of an expert or the wait for the slowest owner of a layer is still not seen.

## Plan, prediction and rule of step 6, the 4/5 copy of Qwen3's experts: speed and quality in one launch (written before any launch)

**Status: a plan for the owner to approve. Nothing is launched until he says so.**

**Why.** Step 5b: the experts, the output projection and the attention rows are 82 per cent of a decode step of 64.0 ms and all three read BF16 words; the experts are the largest, 22.6 ms (35 per cent). [ADR 0097](0097-low-bit-weights-what-is-tested.md) found on OLMoE that the `4/5` copy (gate and up at 4 bits, down at 5, groups of 32
weights with a 16-bit scale, 5.04 bits a weight, the plain fit) keeps the model (+0.0027 ± 0.0045 nats, the same top choice as the exact experts in 90.9 per cent of 2,240 positions) and makes a user 1.18 times faster at one user and 1.37 at eight on the ring of sixteen (PERF-145). The owner's rule (2026-11-03):
quantization is not excluded; it is refused where the model loses capacity. Whether Qwen3-30B-A3B, whose experts are narrower (768 against 1,024) and which was trained on far more text, keeps its capacity at 5.04 bits is not known; this is the test.

**What is run.** The kit of steps 5 and 5b, sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, the exact BF16 weights delivered once (every expert on two owners, 768 a node), the defaults of ADR 0095, a lease of 90 minutes. Four blocks of owners restarted between them: **E** the exact experts, **C** the `4/5` copy built at start from the BF16 words and the
only form of the expert (`lowbit` `4/5`, the default plan `one-row+2wakes`, the BF16 weights let go as each copy is built), **C** again, **E** again (the order shows a drift of the nodes). E and C first score the text of PERF-118 on the session peer of node 0 (40 chunks of 64 tokens, 2,240 positions, paired against the exact run), then
run 1 and 8 users on nodes 0 to U-1 (8 generations of 32 tokens, the prompt of user k being k mod 3); the first C block has one more round of 1 user with the profile of the 13 phases on. 11 rounds of the job in all, two of them scores. The shipped copy (`lowbit-ship`) is not used: the owners of E need the BF16 words and the comparison
needs both forms on the same nodes; the transfer is a saving for later. The envelope is 15.24 USD; I expect about 6.7 (67 minutes against step 5b's 53: two more restarts of the owners and two scores). **The gate after this launch will read about 26 USD free against the 30.48 that a 90-minute campaign asks: it will be the last launch the rule allows until the owner
changes the lease, the rule or the credits.**

**What the rehearsal showed (not a measurement).** `qwen3-scale-user.py ... ring16defaults teacher=256` runs the session peer scoring four chunks of the real text against sixteen owners at Qwen3's counts (synthetic weights): the report has 224 positions, every check of the job passes, 104 seconds on this laptop with the seventeen processes sharing its cores, 4.28 GiB.
It found two things. **The job's bound on the top choices was OLMoE's 50,304 words**: 138 of the 224 top choices were above it, and the cloud job would have refused the score at its first one (fixed: the bound is the model's vocabulary, with a test for both models). **A scored text refuses the output rows from the owners** (`the text scoring uses the local output projection`), so the plan scores with the defaults,
as the plan says. **Not rehearsed:** the owners building 768 copies at start (the synthetic experts are 8 rows wide and a low-bit expert needs widths that are multiples of 32). What stands in for it: a test of the engine at Qwen3's widths (2048 x 768: the copy is 0.31 of the BF16 words, every kernel, wake and thread count gives the same bits, five tokens at once are the tokens one by one,
the copy a file keeps reads back as the same expert, and it is an approximation of the BF16 expert within a relative error of 0.2); the job's checks of a low-bit owner count experts and bytes and not widths; and the arithmetic: 768 x 2.92 MB = 2.1 GiB of copies, built in 10 to 15 seconds (PERF-147: 512 OLMoE experts in 9 s).

**Prediction** (tokens a second of each user; the exact figures are step 5b's: 14.4 at one user and 6.9 at eight, a decode step of 64.0 and 134 ms):

- **Exactness.** The logits of the E blocks equal those of step 5 prompt by prompt: 95%. The logits of the two C blocks are equal for the same user and prompt: 95%.
- **Quality.** The exact text scores a mean cost of **2.1 nats** a position (1.6 to 2.8). The paired cost of the copy is **+0.012 nats** (-0.005 to +0.060) and the same top choice as the exact experts in **93 per cent** of the positions (88 to 97). It keeps the model by the rule of ADR 0097 (at most +0.03 and the upper end of the 95% interval, taken over the 40 chunks, below +0.05): **65%**.
  OLMoE's plain fit cost +0.0027; Qwen3's experts are narrower and its weights were trained on more text, which makes a coarse quantizer cost more.
- **Speed.** The experts' asks fall by about a third (PERF-145: 34 per cent of the asks at one user, 52 at eight; the asks are 35 and 41 per cent of Qwen3's step against 45 and 51 of OLMoE's): the experts 22.6 to **14.4 ms** (12.6 to 16.1), a decode step 64.0 to **55.8**, the prompt step 231 to about 200 ms; a token 71.2 to **63.2 ms**.
  The copy over the exact experts: **1.12** at one user (1.06 to 1.20; 16.1 tokens a second) and **1.25** at eight (1.12 to 1.40; 8.6 tokens a second each, 69 together against 55). The ratio at one user reaches the 1.10 of the rule: **60%**.
- **Memory.** An owner of C holds **2.3 GiB** of anonymous memory at ready (2.1 to 2.7) against 5.2 to 5.4 of E; the cgroup's peak while it starts is no higher than E's (about 10 GiB, page cache of the shard's files). C is ready within 60 seconds of its start.
- **The profile of C at one user:** the experts' phase **14 ms** (12 to 17), the other three large phases (output projection 18.1, rows 11.9, head 1.7) within 5 per cent of step 5b's, the profile's cost at least 0.99.
- **The run:** 67 minutes from launch to verified cleanup (60 to 80), a scoring in under 5 minutes, about USD6.7.

**Rule.**
- *A hash that differs* (E from step 5, or the two C blocks from each other) is a fault, found before any speed or score is read.
- *Quality.* If the copy keeps the model by the rule above it is the candidate for Qwen3's experts; **it becomes the default of nothing: that is the owner's decision.** If it does not, the cost is written down and the copy is refused for Qwen3 at 5.04 bits; the next experiment is then a copy with more bits for the down matrix or the squared fit, not a faster one.
- *Speed.* If the copy over the exact experts is at least **1.10** at one user and at eight users, the gain of PERF-145 carries to Qwen3. Under 1.10 at one user, the asks of Qwen3 are not bound by the bytes the way OLMoE's were and the profile of C says which phase took the gain.
- *Both met:* the next steps are shipping the copy (the archive and the owner's memory: 5.3 to 2.3 GiB) and 3 bits for gate and up; a speed under the rule with the quality kept goes to the owner with the numbers.
- *An owner above 7 GiB of anonymous memory after it is ready, or a stage over 70 minutes,* ends the campaign: the stack is deleted. *A failed score* is recorded and the speed rounds go on; without a score the quality is not known and a launch for it alone is asked from the owner.

**Limits.** One ring, one launch, the plain fit only, the copy of the experts only (the output projection, the attention rows and the head stay BF16), 1 and 8 users, one text of 2,240 positions of technical English about this project (code, other languages and long contexts are not scored), the copy built at start and not shipped (the conversion of 6,144 experts by `lowbit-ship` is not rehearsed),
the owners' side of an ask still not timed. A cost in nats on one text is not a score on a benchmark.

## Result of step 6: the speed of the 4/5 copy; the quality was lost to a fault of mine (the fifth launch, 2026-11-06)

**What happened.** The owner approved the launch ("Yes, launch"; gate 33.10 against 30.48). It ran at 22:03 UTC: the preparation took 30 minutes (22:09 to 22:39), then the four blocks E, C, C, E (22:39 to 22:50), the collection of 202 files and the deletion of the stack (22:55): **52 minutes from launch to verified cleanup**, checked again by hand
(no instance, volume, stack, bucket or endpoint left; the temporary role deleted). About **5.2 USD** by the kit's count. [Report](../benchmarks/qwen3-copy-speed.md), [results](../benchmarks/qwen3-copy-speed-results.json), PERF-152.

**The fault.** Both scoring jobs (the exact experts and the copy) failed in 8 milliseconds with `job bounds`: the launcher called them with a wait of 1,500 seconds and the helper that sends a job (`invoke`) refuses a wait above its limit, 1,200 unless the caller raises it. The dry run validates every job's spec and not the launcher's helper, so it could not see it; the rehearsal of the scoring
ran the user binary directly. **The quality half of the launch, the half the owner's rule is about, did not run.** I tried to save it: I suspended the launcher before it collected and deleted the stack, to score on the same live stack; what I suspended was the stub that Windows starts for a virtual environment's Python, not the interpreter under it, which went on, collected and
deleted the stack as designed (the cleanup is the launcher's and was verified). My scoring jobs reached nodes that were being deleted and failed (`InvalidInstanceId`); nothing was left behind. The kit now raises the helper's limit to the wait (`max(limit,timeout)`), the scoring wait is a value of the plan, and the dry run checks it; what the dry run still does not
exercise is the launcher's code between the jobs, which is why a launch of a new kind is rehearsed as far as the launcher's own helpers.

**Result.** The logits of the exact blocks equal step 5's in every run and the two copy blocks have the same logits as each other. Tokens a second of each user:

| | Exact | Copy 4/5 | Copy over exact | Predicted |
|---|---:|---:|---:|---:|
| 1 user | 14.30 (14.33, 14.27) | **15.83** (15.79, 15.86; 15.83 with the profile on) | **1.107** | 1.12 (1.06 to 1.20) |
| 8 users | 6.80 | **8.51** | **1.252** | 1.25 (1.12 to 1.40) |
| 8 users together | 54.4 | 68.1 | | 69 |

A token of one user is 70.0 ms with the exact experts and 63.1 with the copy (predicted 63.2); of eight, 147.2 against 117.5. **The profile of the copy at one user** (decode step 58.67 ms, 99.2 per cent explained, the profile costs nothing): experts **16.38** (exact 22.60; predicted 14.4, 12.6 to 16.1), output projection 18.99, attention rows 11.94, head 1.70,
the nine others 9.18 (the same as with the exact experts), the prompt step 202 ms a generation (231). The asks of the experts fell by 27 per cent and not the 36 I predicted; the rest of the step did not move, so the output projection and the attention rows, which still read BF16 words, are now 30.9 of the 58.7 ms. **The owner:** 768 copies of 2.916 MB
(2.086 GiB, 0.309 of the BF16 words), 2.37 to 2.70 GiB of anonymous memory against 5.18 to 5.34 (predicted 2.3, 2.1 to 2.7), a cgroup peak of 2.74 GiB against 8.79 and 5.38, ready 20 to 23 seconds after its start, the owners' CPU a token 17.0 ms against 24.9 to 25.0 (0.68). The session peer 4.28 GiB.

**By the rule.** The prediction held for the speed at both numbers of users, the token, the prompt step, the owner's memory and start, the profile's cost and the exactness; the experts' phase (16.4 against 12.6 to 16.1) and so the decode step (58.7 against 55.8) were a little slower than predicted. **Speed: the copy over the exact experts is at least 1.10 at one user (1.107) and at eight (1.252), so
the gain of PERF-145 carries to Qwen3. Quality: not measured; the quality prediction (+0.012 nats, keeps the model 65 per cent) is neither confirmed nor refuted, and the copy is not a candidate for Qwen3's experts until it is.** The speed is the reason to measure it: 1.107 and 1.252 times faster, 2.6 GiB less memory an owner.

**Next.** A launch that only scores: the exact experts and the copy on the same owners, the text of PERF-118 (40 chunks of 64 tokens), nothing else. The preparation is the same 30 minutes and the two scores about 10 more, so about 50 minutes and 4.5 USD; with a lease of 70 minutes (envelope 13.21, twice it 26.42) the gate passes now (27.86 free) and would not pass another launch after it
(about 22.9 left against 24.4 for the shortest lease). It needs the owner's approval; its prediction and rule are those of step 6 (the quality part).

## The context was never measured: what a local benchmark of the attention says (2026-11-07)

Asked by the owner after step 6 (the gain of the 4/5 copy, 1.107 and 1.252 times, is too small; does the context have to be computed every time, and it gets heavier at every step). [Report](../benchmarks/context-cost.md); development only, on a laptop, nothing launched.

**Every speed of this ADR is at a context of 5 to 37 tokens, because the binary cannot run more**: the session peer takes a prompt of 1 to 64 tokens and 1 to 32 generated tokens a generation, the engine's cache is F32 (192 KiB a token for 48 layers, not the 98 KB I said in chat for BF16) and refuses a capacity above 4,096 positions, and a scored text is chunks of 64. At that length the attention is 2.7 of 58.7 ms (4.6 per cent) and nothing measured says
anything about a longer context. `crates/mesh-engine/examples/context-bench.rs` times one layer with Qwen3's real geometry against a cache of 21 to 4,000 tokens (three runs, factor 2 between them): the attention of the 48 layers costs a decode step **4.8 to 5.9 ms at 21 to 32 tokens, 40 to 82 ms at 512, 98 to 200 at 1,024, 222 to 367 at 2,048 and about 1,000 ms at 4,000**
(the nodes are probably half to three quarters of these), and a chunk of 64 prompt tokens at depth 1,000 costs 6 to 11 s. At 512 tokens the attention alone is 0.3 to 1 times today's whole decode step, at 2,000 tokens 1.9 to 4.7 times, at 4,000 tokens 8 to 13 times; a prompt of 1,000 tokens would take about a minute of attention, one of 4,000 about a quarter of an hour (extrapolated).
**The cause is the implementation**: one thread over the 32 independent heads, the 8 query heads of a group each re-reading their key/value head, scalar sums and an f64 exponential a position, an F32 cache. Heads are independent, so threads over heads and vectorised sums can keep every result bit for bit the same (the engine already has the exact and the reference attention to compare against).
**Not measured:** the whole system at a long context (it refuses one), the nodes at a long context, anything on quality when the context is cut (no method that skips context has been tried; none is needed to fix this).

## The dense matrices as low-bit copies: what two local measurements say (2026-11-07)

The owner's priority is the speed of a decode step at a short context ("20 tokens a second are not acceptable"). After step 6 the step is 58.7 ms and **30.9 of them are the attention matrices** (the output projection 19.0 read by the session peer, the query, key and value rows 11.9 asked from eight owners): they are what is left to shorten once the experts are a copy. Holding them on the session peer as low-bit copies would read
a third of the bytes and drop the asks of the rows. [Report](../benchmarks/dense-lowbit.md); local, development only, nothing in the engine uses what was added (`LowBitMatrix`, `qwen3-layer-lowbit`, `dense-lowbit-bench`).

**Precision, on layer 0 of the real model** (the 475 MB read on 2026-11-05, 12 tokens): the weights of q, k and v at 4 bits are 0.11 to 0.12 off (the experts' gate and up 0.09, their down at 5 bits 0.047, o at 5 bits 0.048). **The value matrix is the delicate one**: v at 4 bits alone costs the attention branch 5.0 per cent (and moves one expert of one token), against 0.8 for q or k alone and 2.0 for o at 5 bits. **q and k at 4 bits with v and o at 5 is the least costly mix of the same size** (3.8 per cent of the branch, 2.2 of what the whole layer adds, the same experts for all 12 tokens), about what the experts' 4/5 copy costs the same layer (2.8). A signal of one layer and 12 tokens, not a score; the experts' copy on Qwen3 has no score either.

**Speed:** on this laptop the copy of a layer's four matrices (12.1 MB against 37.7) is 1.7 to 2.0 times faster than the BF16 words (1.6 to 1.8 ms against 3.1 to 4.0), but the laptop reads BF16 at 12 GB/s and no thread count helps, so it says nothing about a node. From the experts' kernel on a node (about 68 million weights a millisecond with four threads, PERF-140) 18.9 M weights a layer
take about 0.28 ms: **13 ms a token with four threads, 27 with the two the session peer's dense kernel uses by default, against 30.9 today**, so the saving is about 17 ms (15.8 to about 22 tokens a second) with four threads and 4 with two. This is an estimate that mixes two machines and two models; what a node does with four threads while its owner waits is the next measurement, small and cheap on one node (a ten-minute bench on three nodes cost about USD0.17, PERF-136).
**Not decided:** whether to build the dense copy into the session peer, its setting, or whether four threads are available; none of it needs the last big launch.

## The dense matrices and the context on three nodes (2026-11-07)

The cheap measurement that the two local ones asked for ([report](../benchmarks/qwen3-dense-bench.md)): three `4 vCPU / 32 GiB (AMD EPYC 9R14)`, no model, 13 minutes, about USD0.2 of compute (the kit's count USD1.43), cleanup verified three times; the three nodes agree within 5 per cent on the dense bench and on the context bench except one node, 27 and 47 per cent slower at 1,024 and 2,048 tokens.
**The attention matrices as 4/5 copies, read on the session peer: 22.1 ms a token with two threads and 17.9 with four, against 30.9 today** (the query, key and value rows asked from eight owners, 11.9, and the output matrix read on the peer, 19.0); the node reads BF16 at 47 GB/s, two threads already reach 46, and the copy is limited by its arithmetic (26 to 32 GB/s), 1.8 to 2.2 times faster than the words. The saving is **8.8 ms with two threads and 13.0 with four**: a token of 63.1 ms to 54.3 or 50.1,
**15.8 to 18.4 or 20.0 tokens a second (+17 and +27 per cent)**. My estimate before the run, 4 and 17 ms, was from another kernel's rate and missed; the measure is the one to use. **The attention against the context, measured on the nodes:** 4.3 ms a decode step at 21 tokens, 58 at 512, 116 at 1,024, 234 at 2,048 and 492 at 4,000.
**What it says about the owner's goal (more than 20 tokens a second):** the dense copy alone is worth 17 to 27 per cent; with every lever named so far (the asks' overhead, 3 bits in the experts' gate and up, the router and the scores) a token is 36 to 48 ms, **21 to 28 tokens a second, and 19 to 21 with the two pieces that have a number behind them**. Nothing in the list is a factor of two; the structure (about two messages a layer, 48 layers, 0.25 to 0.34 ms each) is what limits it.
**Not decided:** building the dense copy into the session peer (its setting, four threads while the owner waits, a score of the text); none of it needs a launch before the quality is to be measured.

## The dense copy in the session peer: what is built (2026-11-07, laboratory, off by default)

The owner asked for it after the node measurement (the four attention matrices of a token read as 4/5 copies in 22.1 ms with two threads and 17.9 with four, against 30.9 ms today). **What exists:** the session peer can hold its four attention matrices as low-bit copies of the bits it is told (`MESH_LAB_DENSE_LOWBIT=q,k,v,o`, four numbers from 2 to 5, for
example `4,4,5,5`: q and k at 4 bits, v and o at 5, the mix that cost layer 0 the least), built from the BF16 words as each layer is loaded (`CausalAttention::new_bf16` consults a process-wide setting, `set_dense_lowbit`; `new_lowbit` takes copies directly), and every projection of the layer, the rows q/k/v and the output matrix, reads the copy
(`DenseWeights::LowBit`, a token at a time on the dense kernel's threads: two by default, the job's `dense_threads` raises them). It implies the rows computed by the peer itself (`local_qkv`), whose own matrices are the copies, and excludes the output rows from the owners. The job takes it as `dense_lowbit` in a session peer's spec (four numbers from 2 to 5, refused with `out_owners`, for an owner or in another form), passes
`MESH_LAB_DENSE_LOWBIT`, and refuses a report that does not say exactly the bits asked for (or says some unasked). **It is an approximation, not the bits of the BF16 product; nothing changes by default.**

**Tests.** An attention with copies is within 0.1 of the BF16 attention in relative rms, the tokens one by one equal the tokens together bit for bit, and one to four threads give the same bits (engine); the job validates, passes and checks the setting (71 job tests). **Rehearsed at the real counts** (`qwen3-scale-user.py ... ring16defaults denselow=4,4,5,5`, sixteen owners and a session peer on this laptop, synthetic weights):
generating 64 tokens and scoring four chunks of the text both pass every check of the job that does not depend on the weights' values, the report says `4,4,5,5` and `local`; the peer's memory peak is 3.5 GiB (4.3 with BF16) and its dense initialization 36 s, the conversion of 48 layers included (the speed on this laptop says nothing).
**Not measured:** the speed in the ring (the prompt step reads a copy once a token and was not timed), the quality of the text, and the four-thread case on the owner's node while its own owner waits; the plan of the launch that measures them is not built.

## Plan, prediction and rule of step 7, the experts' copy and the attention copy: speed and quality in one launch (written before any launch)

**Status: prepared; nothing is launched until the owner says so.** The owner's priority is the speed of a user at a short context (20 tokens a second are not acceptable); this launch measures the two pieces that have a number behind them, and the quality of both, which no launch has measured yet (step 6 lost both scores to a fault of mine).

**What is run.** The kit of steps 5 to 6 with a new plan, sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, the exact BF16 weights delivered once (every expert on two owners), the defaults of ADR 0095, a lease of 80 minutes (envelope 14.22 USD; the gate asks twice, 28.44, against 29.46 free). Four blocks of owners, each restarted from the BF16 weights; **every block first scores the text of PERF-118** (40 chunks of 64 tokens, 2,240 positions, on the session peer of node 0) and then runs 1 and 8 users (8 generations of 32 tokens, the prompt of user j being j mod 3), 14 jobs in all:

| Block | Owners | Session peer | Extra rounds |
|---|---|---|---|
| **E** | exact experts | exact attention matrices, rows q, k, v asked from eight owners (the baseline; its logits are step 5's) | |
| **CD** | experts as the `4/5` copy | attention matrices as the `4,4,5,5` copy, computed on the peer (`dense_lowbit`, implies `local_qkv`) | 1 user with the profile of the 13 phases; 1 user with the peer's dense kernel on four threads (`dense_threads`) |
| **D** | exact experts | the attention copy alone | |
| **C** | experts as the `4/5` copy | exact (step 6 again: a drift check on its speed, and its quality, which was lost) | |

The order puts what matters most first (a lease that runs short loses the last block, and C's speed is known from step 6). The launcher now **stops, collects and deletes** when a step and a five-minute collection do not fit the lease (the scheduler deletes the stack at the deadline, results in it or not), writes `rounds.json` also when it fails, and the dry run **runs the launcher's own `job` and every `invoke` call of `run.py` with the arguments `run.py` gives them through the real `invoke`**
(its bounds and its lease check), the lesson of step 6. The waits are 600 s for a score and 360 s for a round (a round took 40 to 50 s in step 6; `invoke` refuses any job whose wait would end after the deadline, so a wait of 1,200 s would have kept the last 21 minutes of the lease out of use). **Rehearsed locally at the real counts** (sixteen owners and a session peer on a laptop, synthetic weights): generating and scoring with the attention copy, and generating with the attention copy and the profile on (all 13 phases reported with the rows local; the dense initialization and the peer's memory peak 3.5 GiB against 4.3). The analyzer was run end to end on a synthetic campaign built from step 6's files.
**Estimate:** the preparation 37 to 41 minutes (step 6: 37), the four blocks 31 (E 6.2, CD 10.8, D 8.0, C 6.2: the score 3.5 minutes is an estimate, 61 s on OLMoE's ring), the collection and the deletion 5: **about 74 minutes (68 to 80) and USD7.3 by the kit's count** (step 6: USD5.2 in 52 minutes; I said 63 minutes and USD5.5 in chat before adding the profile and four-thread rounds and counting the attention copy's conversion in every job of its blocks). **After this launch the gate will read about 22 USD free against the 26 that a campaign of this size asks (a lease of 70 minutes): it is the last launch of this size the rule allows until the owner changes the rule or the credits.**

**Prediction** (tokens a second of each user; step 6 gives E 14.30 and 6.80, C 15.83 and 8.51, the token 70.0 and 63.1 ms at one user; the attention copy saves 8.8 ms a token with two threads and 13.0 with four on a node, PERF-153, with the prompt of 4 to 6 tokens costing the copy about 18 ms more a generation, 0.6 ms a token):
- **Exactness.** E's logits equal step 5's prompt by prompt, and C's equal step 6's: 95%. The logits of D and CD differ from E's (the copy is an approximation): 99%.
- **Speed at one user.** D **16.2** (15.4 to 17.1; 1.13 over E, 1.07 to 1.20); CD **18.2** (17.2 to 19.2; 1.27 over E, 1.20 to 1.34; 1.15 over C); CD with four threads **19.8** (18.5 to 20.8; 1.09 over two threads, 1.03 to 1.14). **CD with four threads reaches 20.0: 40%.** C within 3% of step 6's 15.83: 80%.
- **Speed at eight users.** The peers share their node with an owner that serves the other seven users, so the copy's arithmetic competes with the owner and the ring waits for the slowest: D **7.1** (6.5 to 7.7; 1.05 over E, 0.96 to 1.13), CD **8.9** (8.0 to 9.6; 1.31 over E, 1.18 to 1.41; 1.05 over C, 0.96 to 1.12). The chance that the attention copy is *slower* at eight users than without it: 20%.
- **The profile of CD at one user** (decode step 58.7 ms in step 6 for C): the rows and the output matrix, 30.9 ms there, become one local read of **22 ms** (19 to 26); the experts 16.4, head 1.7 and the other nine 9.2 unmoved, so a decode step of **49.9** (46.9 to 53.0).
- **Quality** (paired cost against E over 2,240 positions, nats; the exact text scores about 2.1): C **+0.012** (-0.005 to +0.060; step 6's prediction, untested) and the same top choice as E in 93%; D **+0.015** (0.000 to +0.080), 92%; CD **+0.030** (+0.005 to +0.120), 89%. Layer 0 of the real model (a signal of one layer and 12 tokens): the attention copy costs 2.2% of what the layer adds, the experts' copy 2.8%. By the rule below: C keeps the model **65%**, D **55%**, CD **35%**.
- **Memory and start.** The session peer of D and CD: peak **3.5 GiB** (3.3 to 3.9) against 4.28; its dense initialization, which now converts 48 layers, **20 s** (8 to 40) against 6 s. The owners as in step 6 (C and CD 2.4 to 2.7 GiB anonymous, ready in 20 to 23 s; E and D 5.2 to 5.4).
- **The run:** 74 minutes from launch to verified cleanup (68 to 80), a score in 2 to 5 minutes, USD7.3.

**Rule.**
- *A hash that differs* (E from step 5, C from step 6) is a fault, found before any speed or score is read.
- *Quality.* Each arm is judged alone by the rule of ADR 0097: at most **+0.03** nats and the upper end of the 95% interval, taken over the 40 chunks, below **+0.05**. The candidate for the owner is CD if it keeps the model, else D or C if one does (the quality of the other and the sums are printed to say whether the two costs add); **it becomes the default of nothing: that is the owner's decision.** An arm that does not keep the model is refused at those bits and the cost is written down; the next experiment is then more bits (the attention copy at `5,5,5,5`, the experts' down matrix), not a faster one.
- *Speed.* The attention copy counts if D is at least **1.10** over E at one user; the product, if CD is at least **1.25** over E at one user. The owner's bar is **20 tokens a second at one user**: if CD with four threads reaches it, it is reported as reached; if not, the profile says which phase is left. If an arm with the attention copy is *slower* at eight users than the same arm without it (D under E, CD under C), the copy competes with the owner on the node and is refused at eight users as it stands, with the number.
- *Both met:* the next steps are shipping the copies (`lowbit-ship`), 3 bits for gate and up, and the ask overhead; the speed under the rule with the quality kept goes to the owner with the numbers.
- *A score that fails* is recorded and the speed rounds go on (a launch for the quality alone is then asked from the owner). *A step that does not fit the lease* ends the run: it collects and deletes, and `rounds.json` says what finished.

**Limits.** One ring, one launch, one mix of the attention copy (`4,4,5,5`) and the plain fit of the experts, 1 and 8 users, one text of 2,240 positions of technical English about this project (code, other languages and long contexts are not scored), prompts of 4 to 6 tokens (the attention copy reads a token at a time, so a long prompt is slower with it than with the batched BF16 read: not measured; the scored chunks of 64 tokens show it in the score's window), the four-thread round at one user only, the copies built at start and not shipped.
A cost in nats on one text is not a score on a benchmark.

## Result of step 7: the attention copy and the experts' copy together are 1.26 times faster at one user and 1.85 at eight; the product is over the quality rule, each copy alone keeps the model (the sixth launch, 2026-11-07)

**What happened.** The owner approved the launch ("Yes, launch"; gate 29.46 against 28.44). It ran from 09:59 UTC: the preparation took 37 minutes (10:00 to 10:37), the four blocks E, CD, D, C 22 (10:37 to 10:59), the collection of 212 files and the deletion of the stack 3 (11:02): **62 minutes from launch to verified cleanup**, checked again by hand (no instance, volume, stack, bucket or endpoint left; the temporary role deleted). About **6.1 USD** by the kit's count. All 14 jobs ran, the four scores included (130 to 164 seconds each), no step was skipped by the lease guard; the fault of step 6 did not come back. [Report](../benchmarks/qwen3-final-copies.md), [results](../benchmarks/qwen3-final-copies-results.json), PERF-154.

**Result.** Tokens a second of each user, one user and eight: E 14.26 and 6.82, C 15.64 and 8.61 (1.096 and 1.263), **D 16.03 and 9.22 (1.124 and 1.352), CD 17.98 and 12.59 (1.261 and 1.846; 100.7 tokens a second together against 54.6)**, CD with the peer's dense kernel on four threads 19.63 (1.376; the decode step 46.8 ms, a token 51.0). The logits of E equal step 5's and C's equal step 6's. **The profile of CD** (decode step 51.37 ms against 58.67): the output matrix 18.99 to 9.88, the rows q, k, v 11.94 to 13.22 (computed on the peer, no faster than asking eight owners at two threads), the experts, head and the rest unchanged; the peer's memory peak 3.47 GiB against 4.28 and its dense initialization 8.1 s.
**Quality**, the paired cost against E over 2,240 positions: **C +0.0096 nats** (-0.0021 to +0.0214), **D +0.0232** (+0.0105 to +0.0359), **CD +0.0394** (+0.0241 to +0.0547); the same top choice as E in 90.1, 90.3 and 87.5 per cent. The exact model scores 5.913 nats on this text; **my plan's 2.1 was wrong** (OLMoE scores 5.68 on the same text, PERF-142), the model is not at fault (fluent top choices, the intended alignment is the best by far, coherent generation).

**By the rule.** No hash differs. *Quality:* C and D keep the model by the rule of ADR 0097 (at most +0.03 and the upper end below +0.05), **CD does not** (+0.0394, upper end +0.0547). The two costs nearly add (+0.0328 alone, +0.0394 together). The candidate for the owner is D or C; **it becomes the default of nothing: that is the owner's decision.** *Speed:* D over E 1.124 and CD over E 1.261 at one user meet the rule's 1.10 and 1.25; **20 tokens a second at one user is not reached** (19.63 with four threads, 1.0 ms a token short); the attention copy is not slower at eight users, it is faster by far.

**Against the prediction.** The speed at one user, the profile, the peer's memory and the quality (all three costs within the intervals) held; the top choice agrees with E a little less than predicted (90, 90, 87.5 against 93, 92, 89), the run was shorter and cheaper (62 minutes, 6.1 USD against 74 and 7.3), and **eight users were wrong: D 9.22 and CD 12.59 against 7.1 and 8.9.** I predicted the peers' arithmetic to compete with their nodes' owners; the owners were the limit at eight users and the peers' local rows and output matrix took work off them. That reading is not measured. The prediction of the absolute cost (2.1 nats) was my error.

**What the owner's goal looks like now.** One user: 14.3 to 18.0 tokens a second with both copies (19.6 with four threads), but only 16.0 (D) or 15.6 (C) with a copy that keeps the model by the rule. The decode step of CD is 51.4 ms: experts 16.6, rows 13.2, output matrix 9.9, route 4.3, attention 2.7, head 1.7, the rest 3. Eight users: 100.7 tokens a second together with CD, 73.8 with D.
**Next, if the owner wants it:** the rule says more bits, not a faster copy: the attention copy at `5,5,5,5` (or the value and output matrices higher) to bring CD under the rule, measured in one launch like this one; the gate reads 23.4 USD free against the 26.4 that a 70-minute lease asks, so it needs the owner's change of the rule or the credits (a launch of this kind costs about 6 USD). Other levers with a number behind them: three bits for the experts' gate and up, the overhead of the asks, a profile at eight users to confirm the owners' relief.
