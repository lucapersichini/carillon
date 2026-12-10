# Eight owners with every expert on two: 36% faster than four owners at the same memory per node, 14% faster than today's best, the same logits to the bit

2026-11-02, thirty-first campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-122](performance-index.md). The owner's priority is the speed of one user and his thesis is
that the work should not need a big machine. [PERF-114](dispatch-layers.md) showed that a layer waits for the busiest owner, and [PERF-116](expert-replicas.md) that holding every expert on two owners shortens the wait
at twice the memory. This campaign asks whether more owners do the same without more memory in each node: the number of owners becomes a parameter of the mesh ([ADR 0083](../adr/0083-more-owners-for-one-user.md),
decision rule written before the run) and a ring of **eight** is run. Machine-readable summary: [ring-of-eight-results.json](ring-of-eight-results.json); raw files stay in ignored local storage.

## What was run

Eight non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (binaries built from `3ec6377`, job and kit at `d291642`), original BF16 OLMoE. The checkpoint is converted once and cut by `id % 8`: each node receives its residue and the previous one (256
experts, 2.42 GB resident), its eighth of the vocabulary head (6,288 rows) and the dense weights of a session peer, and derives its eighth of the query, key and value rows (256 rows of each) at start. Three settings,
the owners restarted between them: **every expert on two owners**, **one copy of every expert** (128 experts, 1.21 GB a node) and the first again. In each, one user generated 8 times 32 tokens, three repetitions on nodes 0, 1 and
2 with their prompts, exactly the repetitions of the four-owner runs they are compared with (those of earlier campaigns on the same node type, which repeated within 0.4% a day apart).
The job checked what each owner reported: its experts, the memory limit, its rows of the head and of the attention matrices; no owner had a session error and the generations of every run were identical.

## Result: the logits are those of four owners, to the bit, and the user is faster

| Owners | Copies | Experts a node | Tokens per second (nodes 0, 1, 2) | Over four owners, one copy | Over four owners, twice (today's best) |
|---|---|---:|---|---:|---:|
| 4 | one (PERF-116, no second owner used) | 256 | 24.34, 24.00, 24.86 | 1.00 | 0.83 |
| 4 | two (PERF-121 and PERF-116) | 512 | 29.44, 28.48, 29.38 | 1.21 | 1.00 |
| **8** | **two (first run)** | **256** | **33.50, 32.49, 33.54** | **1.376, 1.354, 1.349** | **1.138, 1.141, 1.142** |
| **8** | **two (second run)** | **256** | **33.73, 32.51, 33.44** | **1.386, 1.355, 1.345** | **1.146, 1.141, 1.138** |
| 8 | one | 128 | 30.38, 29.43, 30.48 | 1.248, 1.226, 1.226 | 1.032, 1.033, 1.037 |

**All nine runs give the logits of the four-owner runs bit for bit** (the hashes of the 32 steps of each prompt). The two runs of the ring with the second copies agree within 0.7% (1.0068, 1.0007, 0.9971). By the rule written
beforehand both limits are met: the ring is **1.36 times** the speed of four owners at the same memory per node (limit 1.10, worst repetition 1.347) and **1.14 times** today's best (limit 1.05, worst repetition 1.140),
which keeps twice the experts in each node. Eight owners with one copy, at a quarter of today's best's experts a node, are 1.23 times the speed of four owners with one copy and 1.03 times today's best.

## Where the time goes (first repetition, milliseconds a token as the session peer saw them)

| | 4 owners, twice | 8 owners, twice | 8 owners, one copy | Model of ADR 0083 |
|---|---:|---:|---:|---:|
| Token | 34.0 | 29.9 | 32.9 | |
| Experts (the wait for the busiest owner of each layer) | 15.7 | 13.5 | 17.0 | 15.3 / 13.6 / 16.9 |
| Experts the busiest owner holds in a layer | 2.13 | 1.79 | 2.46 | 2.14 / 1.78 / 2.46 |
| Experts asked from a second owner | 34% | 18% | 0 | 35% / 18% / 0 |
| Query, key and value rows | 6.25 | 5.00 | 4.91 | |
| Head | 1.79 | 1.25 | 1.23 | |
| Everything else | 10.3 | 10.1 | 9.8 | |

The model of the expert phase was right to the tenth of a millisecond (13.5 against 13.6, 17.0 against 16.9, 1.79 experts against 1.78). It predicted +23% at the same memory and +5% over today's best; the measure is better,
+36% and +14%, because the model counted only the experts: with eight owners each computes half the rows of the query, key and value matrices and of the head, and those phases got 1.3 and 0.5 ms shorter although
there are twice as many messages. Loading is faster too: a node holds 256 experts and loads them in 6 seconds (4.85 GB and 11 seconds for four owners with every expert twice).

## What it means

- **More peers make one user faster at the same total memory.** The ring of eight with the second copies holds every expert twice, as today's best does: the memory of the mesh is the same, 19.4 GB of experts, spread over eight
  nodes instead of four, and half of it in each. The speed rises 14%; against four owners that hold the experts once, in the same memory per node, 36%.
- **The cost is the number of nodes**: eight small ones instead of four. For a business pilot of 20 to 30 PCs that is the direction (the mesh is made of universal peers); for the cloud it is twice the price an hour.
- **The expert phase follows the model**, so the model is a tool for the next step: sixteen owners with the second copies are predicted at 10.4 ms of expert phase (against 13.6 here) with 128 experts a node.
- **Nothing changes by default.** The owner count is a laboratory parameter (`resident-expert-peer ... SHARDS`, the list of owners of the session peer, the job's `owners`), the placement of the second copies is still the
  ring `id % n` and the previous residue, not a placement by the memory each peer has (ADR 0071), and no peer leaves.

## Limits

One CPU family, three repetitions, one launch of this ring, and the references are from other campaigns (PERF-121 the same day, PERF-116 the day before; the node type repeated within 0.4% there and the two ring runs here
agree within 0.7%, but the comparison is not paired). Eight nodes in one availability zone: the messages per layer are eight, on the one network that the nodes share. The owner count must divide the width (2,048) and the
vocabulary (50,304): four, eight and sixteen do. The speed of a user alone is measured; several users on the ring are not. No owner departed. 41.3 minutes from launch to verified cleanup (compute upper bound about USD1.8);
four launches before it stopped earlier and left nothing: the template of eight nodes was over stack template's limit of 51,200 bytes as written (nothing created), the preparation of node 4 was refused by my own validation of the
node number (about 10 minutes of nodes, about USD0.5), the role of the stack was not yet visible to stack template seconds after its creation (nothing created; the supervisor now waits 45 seconds), and the download of the model from its source
timed out on two large files (about 25 minutes of nodes, about USD1.2; the download of a slow file is now asked again once). The credit gate was checked before each launch (USD114.31 remaining, estimated unposted spend USD45.87 to USD49.04,
campaign at most USD8.29); billing is not final and this is not an invoice. Cleanup verified for all five launches: no instance, no volume, no stack, temporary role deleted.
