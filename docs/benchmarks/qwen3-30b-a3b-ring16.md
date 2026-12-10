# Qwen3-30B-A3B runs on sixteen nodes with the same logits in the three arms, 13.8 tokens a second for one user and 54 to 55 for eight together, 768 experts and 5.3 GiB a node

2026-11-06, step 5 of [ADR 0098](../adr/0098-a-qwen3-moe-model-what-is-built-and-tested.md) (prediction and rule written before the first launch; this is the third launch, the first two stopped at the start of the owners on limits that depend on the size of the model, described in the ADR). Machine-readable summary: [qwen3-30b-a3b-ring16-results.json](qwen3-30b-a3b-ring16-results.json). Speed is a measurement of one launch.

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (as every campaign since ADR 0084), root volumes of 200 GiB at 750 MiB/s, glibc binaries. The 19 sources of `Qwen/Qwen3-30B-A3B` at the pinned revision were downloaded into the owned bucket by the stack's own function (19:06 to 19:09 UTC), converted on the coordinator and delivered as the **BF16 words of the experts, every expert on two owners: 768 on each node** (19:09 to 19:36). Two blocks of owners: block 1 with the defaults of ADR 0095 (the attention rows asked from eight owners, the prompt's rows from sixteen), block 2 restarted with the attention rows on sixteen owners and the output rows on eight. Rounds of 1 user with the session peer's own rows (block 1 only), 1 user (twice), then 2, 4 and 8 users; each user 8 generations of 32 tokens, the prompt of user k being k mod 3 (`The capital of France is`, `Rust is a programming language`, `One plus one equals`). Start 18:53 UTC, finish 19:54: 61 minutes.

## Result

| Round | Setting | Users | Each user (tokens/s) | All users | Step (ms) |
|---|---|---|---|---|---|
| 0 | session peer's own attention rows | 1 | 11.5 | 11.5 | 80 |
| 1, 2 | rows from 8 owners | 1 | 13.8 | 13.8 | 67 |
| 3 | rows from 8 owners | 2 | 11.9 | 23.8 | 77 |
| 4 | rows from 8 owners | 4 | 9.3 | 37.4 | 100 |
| 5 | rows from 8 owners | 8 | 6.8 | 54.0 | 138 |
| 6, 7 | rows from 16 owners, output rows from 8 | 1 | 14.6, 14.7 | 14.7 | 62 |
| 8 | block 2 | 2 | 12.4 | 24.8 | 74 |
| 9 | block 2 | 4 | 9.8 | 39.3 | 95 |
| 10 | block 2 | 8 | 6.9 | 55.3 | 135 |

- **The logits are the same in the three arms**: for each of the three prompts all 33 runs (11 rounds, 1 to 8 users) have the same 32 logits hashes and the same tokens.
- **The text is coherent English**, read by me: `The capital of France is` -> " Paris. The capital of the United Kingdom is London. The capital of Germany is Berlin. The capital of Spain is Madrid. The capital of Italy is Rome."; `Rust is a programming language` -> " that has gained significant traction in recent years due to its focus on safety, performance, and concurrency. It was developed by Mozilla Research and first released in 2"; `One plus one equals` -> " two. But in the case of a group of people, one plus one can be more than two. This is called the "synergy effect." What is". Nothing is scored.
- **Memory.** An owner holds 768 experts in the BF16 backend (5.46 to 5.48 GB resident, 1.78 to 1.97 GB saved by the split layout), no load failure, **5.18 to 5.36 GiB of anonymous memory**; the cgroup peak was 8.79 GiB in block 1 (3.4 GiB of it page cache of the shard's files) and 5.4 in block 2. The session peer peaked at 4.3 GiB. The node's limit is 12 GiB.
- **A token of one user** (node 0, milliseconds): block 1 with the peer's own rows 86.7 (expert asks 25.2, head 1.7, the rest on the session peer 59.7); rows from 8 owners 72.3 (24.8 + rows 11.8 + 1.7 + 33.9); block 2 68.4 (24.1 + rows 14.3 + output rows 13.6 + 1.9 + 14.6). For eight users 143 to 148 ms and the session peer uses 0.7 to 0.8 of its 4 cores, against 1.1 to 1.5 for one: it waits.

## Against the prediction

The prediction held for every stage, the equality of the logits, "Paris", the preparation (30 minutes against 33, 22 to 55), the memory of an owner (anonymous 5.18 to 5.36 against 5.3, 4.9 to 6.0) and of the session peer (4.3 against at most 6). It did not hold for the owner's cgroup peak (8.79 GiB against at most 8, page cache) and the speed was low in the range: block 1 with one user 13.8 against 18 (13 to 25), eight users 6.8 against 9 (6 to 13), **block 2 with one user 14.7 against 21 (15 to 29), just under the range**; a token of 72 and 68 ms against the 54 and 47 of the arithmetic. The speed is reported and adopts nothing. Reading the index again after the result: the expert asks of the arithmetic were those of PERF-149 (OLMoE with the 4/5 copy shipped, 6.2 ms for 16 layers) applied to BF16 words; PERF-125's BF16 asks (0.675 ms a layer) give 24.3 ms for Qwen3's 48 layers of smaller experts, and 24.8 were measured, which explains about 10 ms of the 18 (block 1) and 21 (block 2) that the token was over; ADR 0098 step 5b has the plan to profile the rest.

## Limits

One ring, one launch, one setting of the model; the speed of 8 users at most, users on nodes 0 to U-1; the BF16 weights, not the 4/5 copy; nothing scored, and the model is checked by the equality of its arms, the text, and layer 0 against Hugging Face ([layer 0](qwen3-layer0-reference.md)), not by a full reference (61 GB). The parts of a token are the session peer's own counters, not a profile of the 13 phases of a step. 61 minutes from launch to verified cleanup; about USD6 by my count (compute, disks, throughput and endpoints), not an invoice, and the three launches of the model at most about USD14.
