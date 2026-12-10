# ADR 0099: is the chain through one node the right shape for a CPU ring? What a layer's synchronisation costs when more nodes share its work

Date: 2026-11-07. Status: **proposed. The bench is built and rehearsed; nothing is launched; the credit gate refuses the sixteen-node version (see "What blocks the launch").**

## Why

After [ADR 0098](0098-a-qwen3-moe-model-what-is-built-and-tested.md) step 7 the owner asked to question the way the calculation is organised, not to polish it: a single user at 18 to 19.6 tokens a second on sixteen nodes "is too little", and the comparison with how other engines run the model on one CPU is not the point. The right question is whether the shape of the calculation uses a ring of CPUs.

**What the measurements say about use.** A token reads about 1.7 GB of weights (581 MB of attention matrices as copies, 1.12 GB of experts) in a decode step of 51.4 ms: 33 GB/s, against 16 nodes that each read 47 GB/s, 750 GB/s: **about 4 per cent of the memory bandwidth**; the cores are about as idle (about 160 core-milliseconds of 3,290, an estimate). The cause is the shape, not a kernel: a token is a chain of 48 layers, and in each the dense work (23 ms of the step) runs on **one node** while fifteen wait, and the experts' ask (16.6 ms) keeps the owners busy about a fifth of its time.

## The candidate shapes (estimates, not measurements)

| | Change | Where the time goes | Estimate for one user |
|---|---|---|---|
| **A** | The dense work split over `n` nodes (attention heads), the experts on the same nodes, two synchronisations a layer (the attention's partial results; the experts' results) | each node reads `1/n` of 581 MB; every layer pays two exchanges of 8 KB | from 51 to 26-38 ms (1.35-2 times), about 20 ms if the exchange costs what the echo costs |
| **B** | More tokens per synchronisation (verify 4 to 8 candidate tokens a pass; the nodes are idle 95 per cent) | the fixed cost of a layer is paid once for several tokens | 1.5-2.3 times, if the pass of 5 tokens costs about 1.3 times a pass of one (today 4.1 times: 210 ms against 51 ms) |
| **C** | Kernels for the CPU (8-bit activations with VNNI, weights unpacked once for several vectors) | the arithmetic of the dense and expert phases | 1.3-2 times on those phases; matters after A and B |

A and B multiply. What decides A is a number nobody has: **what a synchronisation among sixteen nodes costs with the product's transport and some arithmetic in between**. The floor is known (PERF-130: an 8 KB ask fanned to 16 connections 164 us, to 8 123 us, one token's extra 5.4 us on the wire; five tokens' round trip 81 against 60 us); the product's own ask costs 347 us a layer against 193 of floor at eight nodes (the stack and the wait for the slowest answer).

## What is built

`apps/mesh-peer/examples/sync-bench.rs` (cloud laboratory, no model, no key, frames of zeros): `sync-bench node INDEX ADDRESSES` on every node of a ring at once builds a full mesh and runs the same cases in step, printing one line of JSON with the microseconds of every round at each node; `sync-bench tls-cost` measures on one node what rustls (ring, TLS 1.3, as the product uses it) adds to a round trip of the same sizes, so that the encryption can be added to the raw figures by arithmetic. The cases: a **star** (the hub asks every node of the group, they work `work` microseconds and answer), an **all-to-all** (every node sends its partial to all and waits for theirs), **the experts' ask** (the hub asks eight random workers, 70 us of work each), and a **layer** of design A in its two forms (hub and workers; no hub), each at 1, 3 and 5 tokens, at 4, 8 and 16 nodes, with spinning waits (and four cases with sleeping waits). Cases are run in the order of what decides, a wait that gives up (60 s) ends a node's run with what it measured and says why, and the launcher records a failed pass and runs the next. Tests: the list of cases, four and eight nodes in step on the loopback, the cost of the record layer; clippy and rustfmt are clean.

**Rehearsed** with the Linux binary on this machine: eight processes, the whole list, 15 runs without a stall; sixteen processes on ten cores stall now and then (a frame written and not delivered by the kernel, seconds of waiting; the sockets show bytes queued at the sender): this is the machine (WSL2, more processes than cores) and the reason the bench degrades gracefully, not a result.

## Prediction (floors from PERF-130; written before the launch)

Per round, at the hub or the slowest node, p50, spinning waits, one token:

- star, 16 nodes, no work: **170 us** (150 to 230); with 35 us of work: **205** (185 to 270).
- all-to-all, 16 nodes: **130** (100 to 220), with 35 us of work **165** (135 to 260).
- the experts' ask, 8 workers (a group of 9): **200** (180 to 260); among 16: **210** (185 to 280).
- a layer of design A with a hub, 16 nodes: **525** (450 to 700); without a hub: **465** (400 to 650). One token: 48 layers, **25 ms and 22 ms** (against 51.4).
- five tokens against one in the same case: 1.2 to 1.5 times (PERF-130: 1.36 for one ask).
- the record layer: AES-256-GCM, **8 to 20 us** a message of one token and 60 to 150 for five tokens (this machine measured 18 and 146).

## Rule (before the launch)

Add to a measured layer 2 x 65 us for the product's stack (PERF-130) and the record layer's cost of the messages a node sends and receives, and multiply by 48.
- **Go for A** if that token is at most **36.7 ms** (1.4 times the step of 51.4): a layer of **700 us** or less. Between 700 and 900 us it pays only together with B. Above 900 us A does not pay and the work goes to B and C.
- **Go for B** if the layer at five tokens is at most 1.4 times the layer at one token with the same work (the exchange carries them nearly free); the pass is then built and its acceptance rate measured on real text.
- If eight nodes are within 100 us of sixteen, the ring for A is eight.
- A node that gives up is a result (where the network stalls), not a fault of the plan.

## The credit gate, and how a cloud launch is to be used

**The gate (resolved by the owner's permission, 2026-11-07).** The campaign is sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)` for a lease of 30 minutes (the least the kit allows): about 22 minutes and USD2 by the kit's count, an envelope of 8.27 USD, which the gate doubles to 16.54. The gate read 42.2 USD posted minus 28.24 of spend counted as not yet posted: 13.96 free, a refusal by 2.58 USD. cloud had just posted 9.42 USD, the cost of two campaigns (the 3.72 and the 5.49 that ended on 2026-11-06 at 10:12 and 19:54) that the reserve, which counts everything that ended less than 24 hours before the change of the balance, still counted: they were counted twice.
`spend_bound.unposted_since_last_change` now **credits a drop**: the campaigns that had ended by the reading before the change, oldest first, leave the reserve while their estimates (without the 0.50 each) fit in the drop; nothing that does not fit is credited, so the credit is never more than the drop (five tests: the oldest that fit, never more than the drop, never a campaign that ended after the previous reading, no credit without a drop, the same answer twice).
With it the reserve is 18.03 and the free credits **24.17**, against the 16.54 that the gate asks.

**Rule for the cloud (owner, 2026-11-07: "the tests in the cloud are done with brains").** A launch is made only when (1) the question cannot be answered locally or from what is measured already, (2) every question that needs the same kind of nodes is in the same launch, (3) the prediction and the rule are written before, and (4) the answer changes what is built. This bench alone is not a launch: it waits for the local work that fills the same nodes (the dense kernel with fused rows and several threads; the experts' kernel for several tokens at once), so that one launch of about 30 to 40 minutes answers the synchronisation, the encryption, the dense kernel and the multi-token pass together.

## Launch decided, 2026-11-08: why now, the gate, and what each reading changes

**Why now (the rule for the cloud, point by point).** (1) The question cannot be answered locally or from what is measured: PERF-157 and PERF-158 put 95 percent of a 49 ms token in waiting for exchanges and the token about 8 ms above the floor of its own shape (ADR 0100, "The floor of this shape"); the shape's floor is 96 syncs of sixteen lanes, 15.7 ms a token, and the cost of a sync as a function of the number of lanes (and of a peer-to-peer exchange instead of a hub) is the number nobody has read on nodes. (2) The questions for the same nodes are in the launch (the mesh runs and the record layer's cost); the model rounds of the corrected passes wait for a launch that carries the next feature too (a stack with the model is 75 minutes and USD 13.71 of envelope, which the credits do not allow twice in a day). (3) The prediction and the rule above were written on 2026-11-07, before. (4) The answer changes what is built: a small draft model bounds the gain at about 2 times (ADR 0100, PERF-159), so the lever left for 70 is the cost of a sync.

**The gate.** The kit asked twice the envelope (16.54) and could never pass: cloud shows 31.23, 13.46 are free by the owner's count of 2026-11-08, 11.46 by the kit's old one. The owner chose on 2026-11-08 ("Regola dell'8 novembre") for this launch: the envelope once (8.27), no USD 0.50 for the rest of each campaign, a tolerance of USD 0.15 on a balance drop. Passed with 13.46 against 8.27; the campaign is expected to cost about USD 2.

**What each reading changes (added to the rule above, from the floor analysis).**
- Star at 4 nodes at most **90 us** and at 8 nodes at most **115 us** (p50, one token, 35 us of work): a sync with fewer lanes is cheaper by the floor; the next test is four larger nodes (`16 vCPU / 128 GiB (AMD EPYC 9R14)`, the engine's `MAX_THREADS` raised), because the syncs fall from 15.7 ms to 8.6 to 11 ms a token.
- All-to-all at 16 nodes at most **0.8 of the star** at 16: build the peer-to-peer exchange (a hop less in each sync, no hub).
- Neither: the cost of a sync is the hub CPU for each lane or the network and does not fall with the shape that is cheap to build; stop the search for 70 on this ring, keep the copies, the corrected passes and a draft, and report about 45 tokens a second as the end of this road.

## Result of the launch, 2026-11-08: a sync costs what the floor said, TLS costs 5 microseconds, and the shape is not a lever worth 70

Sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, 12:23:36Z to the verified cleanup at 12:35:13Z (12 minutes, **USD 1.02** by the kit's count; nothing left in the account). Both passes of the mesh and the record layer's cost were measured on every node; the kit called the run "incomplete" because it expected four rounds and counted three (the record layer's two nodes are one round): fixed in the kit, the data are whole. Kept at `.local-lab/qwen-sync-bench-attempt1/`. Medians of the p50 over the nodes and the two passes (spinning waits), microseconds:

| one token | 4 nodes | 8 nodes | 16 nodes |
|---|---|---|---|
| star, no work | 75 to 76 | 105 to 123 | 147 to 161 |
| star, 35 us of work | 110 to 147 | 134 to 158 | 196 to 197 |
| all-to-all, no work | 57 to 61 | 97 to 98 | 145 to 147 |
| all-to-all, 35 us of work | 105 | 127 | 174 to 177 |
| five tokens, star, 35 us | 197 to 203 | 242 to 249 | 395 to 397 |
| five tokens, all-to-all, 35 us | 137 to 144 | 185 to 187 | 389 to 394 |

A layer of design A (two syncs and 105 us of synthetic work): one token, star 399 to 424 at 8 nodes and **485 to 495 at 16**, no hub 387 to 389 and **467 to 470**; five tokens, star 578 to 598 and **722 to 725**, no hub 471 to 476 and **637 to 641**. The experts' ask (eight workers, 70 us each): 152 to 183 among 9, 192 to 194 among 16 (five tokens 227 to 243 and 280 to 284). Sleeping instead of spinning adds 10 to 15 us. **The record layer (TLS 1.3, AES-256-GCM) adds 5.0 us to a message of one token, 19.1 to five tokens, 28.3 to eight.**

**Against the rules written before.** (1) Star at 4 nodes at most 90 us with work, at 8 at most 115: **not met** (110 to 147 and 134 to 158; without work 75 and 105 to 123). (2) All-to-all at 16 at most 0.8 of the star: **not met** (0.89 to 0.90 at one token, 0.98 to 0.99 at five; the whole layer 0.95 and 0.88). So by the third bullet of the note above the cost of a sync does not fall with a shape that is cheap to build. The original rules: A (a layer of 700 us or less after adding the stack): the star layer is 490 + 130 = 620 us, **A holds, and it is built**; B (the layer at five tokens at most 1.4 times the layer at one): the star is **1.48 at 16 nodes and 1.43 at 8, the mesh without a hub 1.37 and 1.22**, so a pass of several tokens is cheaper without a hub, by 84 us a layer (4 ms a pass) at 16 nodes and 115 us (5.5 ms) at 8.

**What it says.** (a) **The product is at the bench's floor:** the star layer at 16 nodes, 490 us with 105 us of synthetic work, becomes about 950 us with the real work (the heads about 90, the experts' slowest owner 473), which is the 942 us the second launch read (PERF-157). There is no stack overhead left to take out; the 158 us the session peer pays outside its lanes (PERF-158) is inside this floor. (b) **TLS is not the cost** (5 us a message). (c) Fewer lanes do cut a sync by 40 to 45 percent (4 nodes 105 us against 177 to 196 at 16) and a peer-to-peer exchange by 10 percent at one token; the only configuration this opens is **four larger nodes**, which is not this ring: derived, with copies, 100 GB/s a node and 16 threads, a layer of about 360 us (17 ms a token, 57 tokens a second at one token a pass); none of the three assumptions is measured, and the engine caps its threads at four. (d) On this ring the road ends near 40 to 50 tokens a second on ordinary text (copies, the corrected passes, a draft of 4.5-bit copies; ADR 0100, PERF-159).
