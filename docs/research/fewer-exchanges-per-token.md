# Fewer exchanges per token (PERF-231, started 2026-11-24)

## Why

The ring of the real Nemotron-H model does 52 sums per token (one per layer), each a butterfly of 4 steps over 16 nodes: **208 sequential exchange steps a token**. A step costs 30 to 37 microseconds in one cluster
placement group (PERF-229) and the pass is 15.8 ms at one row (57 to 66 tokens a second). The token's exchange time is 208 times the step's latency, so the design needs nodes that are close: about 100 ms a token across
availability zones and seconds across regions (derived from typical latencies, not measured here). Bandwidth does not matter (5.4 KB a step).

## The bound for the exact computation

Layer `l + 1` needs every node's contribution to layer `l`, so an exact ring needs at least **one all-to-all per layer: 52 rounds a token**. The butterfly spends 4 steps on each. The room left for the exact computation is
at most 4 times in the number of steps, less in practice because an all-to-all of 16 nodes sends 15 messages a node (PERF-160 and PERF-186 measured TLS/TCP and loopback, not batched UDP on a real network). Beyond that
only approximations reduce the rounds.

## What is being explored (the owner chose these three on 2026-11-24)

| # | Idea | Kind | State |
|---|------|------|-------|
| 2 | One round a layer: every node sends to all the others at once (all-to-all or multicast), sends and receives batched (`sendmmsg` / `recvmmsg`) | exact | not built; a microbench of the per-message cost comes first |
| 3 | More tokens a round: drafts (the draft layer gives 1.9 tokens a pass with 1 draft) and cheaper extra rows; an extra row costs about 12 ms because the integer kernel runs at 40 to 55 G multiply-adds a second a thread, far under the instruction's peak (PERF-217) | exact (speculation keeps the model's tokens) | not started; a better kernel is the lever |
| 4 | Two adjacent layers on the SAME input (their two exchanges become one): `NemotronModel::set_parallel_pairs`; pretrained dense models tolerate it in their middle layers at a cost in accuracy ([Transformer Layers as Painters](https://arxiv.org/abs/2407.09298), Llama2 and BERT; the hybrid Mamba/MoE is untested, and the router of an experts layer after a Mamba-2 layer may choose other experts) | APPROXIMATION, the quality rule of ADR 0097 decides | built and tested on the tiny checkpoint; `nemotron-check --pairs screen` measures every adjacent pair on the integer stack of the base against the BF16 model, then the best 1, 2, ... 14 together; the real-weights run is not made |

The quality budget exists: the integer stack of the base costs +0.004 and -0.0004 nats of the 0.03 allowed (PERF-212). Each pair merged removes 4 exchange steps, about 120 microseconds a token in the cloud ring: 12 or 13
pairs would remove about 1.5 ms of the 15.8, which is the gap to 70 tokens a second.

## Derived: the size of the group against the network (not measured)

Token time = 1.5 x (3.2 GB / N) / bandwidth + 52 x log2(N) x step (3.2 GB is what the 16 nodes read a token, 1.5 the measured compute over the byte floor); it gives 14.3 ms for the cloud ring against 15.8 measured.
Tokens a second, nodes of 70 GB/s: step 60 microseconds (a guess for 10 GbE): N=2 27, N=4 43, N=8 56, N=16 60; step 120 (a guess for 1 GbE): 25, 34, 37, 34. On a slow network a group of 4 does about what 16 do.
Idea 1 of the owner's list (small groups, several of them) is not pursued.

## Not measured

Any LAN of real PCs; PCs in use by people (the ring waits for its slowest node at each of the 52 layers); a Windows or Wi-Fi network; the cost of 15 batched messages a round; the pair merging on the real weights.

## Results so far (2026-11-25)

- **Idea 2, one round to every node:** measured on the real ring with 1 to 4 partners at once (PERF-233): each extra message in the round costs 5 to 8 microseconds against a step of 31 to 39, so a round to all 15 is extended to 107 to 154 microseconds against the butterfly's 125 to 155. It does not pay on this stack.
- **Idea 3, cheaper rows:** the integer kernel is not the limit (PERF-232); on the ring a Mamba-2 layer is 70 to 90 percent its two projections, the serial work of a row 21 of about 120 microseconds, so a kernel or a vectorization of the row's work could give 0.2 ms at most (PERF-233).
- **Idea 4, pairs of layers:** on Lightning's real weights the best 8 to 11 pairs add about 0.01 nats to the integer stack, which is itself outside the quality rule on Lightning (PERF-231); about 1.4 ms of the 15.8 would go (derived), the 70 tokens a second. To be measured again on held-out texts and on the Nano, and built in the ring.
- **The model:** the Nano without drafts reads 53.8 to 63.0 tokens a second with today's code, the same as Lightning without drafts; the Nano's integer stack is inside the quality rule (PERF-212).
- **Idea 4 on the Nano (PERF-235, 2026-11-25):** the sets picked on Lightning add +0.07 to +0.21 nats on the Nano's weights and held-out texts (all outside the rule; the stack alone is inside): the pairs lever is closed as picked.
