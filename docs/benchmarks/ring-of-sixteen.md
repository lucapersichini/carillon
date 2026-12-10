# Sixteen owners with every expert on two: 8% faster than the ring of eight at half the experts a node, 23% faster than four owners, the same logits to the bit

2026-11-02, thirty-second campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-123](performance-index.md). [PERF-122](ring-of-eight.md) showed that eight owners make one user faster than
four at the same memory per node. This campaign asks whether the curve goes on: a ring of **sixteen** owners, the whole vCPU quota of the account, with the decision rule written before the run
([ADR 0084](../adr/0084-sixteen-owners-for-one-user.md)). Machine-readable summary: [ring-of-sixteen-results.json](ring-of-sixteen-results.json); raw files stay in ignored local storage.

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (binaries built from `94fcc95`, job and kit at `db3ebf1`), original BF16 OLMoE. The checkpoint is converted once and cut by `id % 16`: each node receives its residue and the previous one (128
experts, 1.21 GB resident), its sixteenth of the vocabulary head (3,144 rows) and the dense weights of a session peer, and derives its sixteenth of the query, key and value rows (128 rows of each) at start. Three settings,
the owners restarted between them: **every expert on two owners**, **one copy of every expert** (64 experts, 0.6 GB a node) and the first again. In each, one user generated 8 times 32 tokens, three repetitions on nodes 0, 1 and
2 with their prompts, exactly the repetitions of the runs they are compared with (those of earlier campaigns on the same node type).
The job checked what each owner reported: its experts, the memory limit, its rows of the head and of the attention matrices; no owner had a session error and the generations of every run were identical.

## Result: the logits are those of four and eight owners, to the bit, and the user is faster

| Owners | Copies | Experts a node | Tokens per second (nodes 0, 1, 2) | Over eight owners, twice | Over four owners, twice | Over four owners, one copy |
|---|---|---:|---|---:|---:|---:|
| 4 | one (PERF-116) | 256 | 24.34, 24.00, 24.86 | | | 1.00 |
| 4 | two (PERF-121, PERF-116) | 512 | 29.44, 28.48, 29.38 | | 1.00 | 1.21 |
| 8 | two (PERF-122, mean of two runs) | 256 | 33.61, 32.50, 33.49 | 1.00 | 1.14 | 1.36 |
| 8 | one (PERF-122) | 128 | 30.38, 29.43, 30.48 | 0.90 | 1.03 | 1.23 |
| **16** | **two (first run)** | **128** | **36.01, 35.40, 36.37** | **1.071, 1.089, 1.086** | **1.223, 1.243, 1.238** | **1.480, 1.475, 1.463** |
| **16** | **two (second run)** | **128** | **35.87, 35.19, 36.52** | **1.067, 1.083, 1.090** | **1.219, 1.235, 1.243** | **1.474, 1.466, 1.469** |
| 16 | one | 64 | 32.80, 32.19, 31.94 | 0.976, 0.991, 0.954 | 1.114, 1.130, 1.087 | 1.348, 1.341, 1.285 |

**All nine runs give the logits of the four-owner and eight-owner runs bit for bit** (the hashes of the 32 steps of each prompt). The two runs of the ring of sixteen agree within 0.6% (0.9961, 0.9939, 1.0040). By the rule
written beforehand the ring is **faster than the ring of eight**: on the mean of its two runs it is **1.081 times** the speed of eight owners with every expert on two (limit 1.05 on average, worst repetition 1.069, none below
1.00). It is 1.23 times today's best before the ring of eight (four owners with every expert twice) and 1.47 times four owners with one copy, in a quarter and half of the experts a node. Sixteen owners with one copy of every
expert (64 experts a node) are 1.07 times eight owners with one copy and 0.97 times the ring of eight, which holds four times the experts in each node.

## Where the time goes (first repetition, milliseconds a token as the session peer saw them)

| | 4 owners, twice | 8 owners, twice | 16 owners, twice | 16 owners, one copy | Model of ADR 0084 (4 / 8 / 16 twice / 16 one) |
|---|---:|---:|---:|---:|---|
| Token | 34.0 | 29.9 | 27.8 | 30.5 | |
| Experts (the wait for the busiest owner of each layer) | 15.7 | 13.5 | 11.05 | 14.2 | 15.3 / 13.6 / 10.4 / 14.2 |
| Experts the busiest owner holds in a layer | 2.13 | 1.79 | 1.16 | 1.90 | 2.14 / 1.78 / 1.14 / 1.90 |
| Experts asked from a second owner | 34% | 18% | 17% | 0 | |
| Query, key and value rows | 6.25 | 5.00 | 5.94 | 5.75 | |
| Head | 1.79 | 1.25 | 1.16 | 1.17 | |
| Everything else | 10.3 | 10.1 | 9.6 | 9.4 | |

The expert phase follows the model in what it holds (the busiest owner has 1.16 experts of a layer against the 1.14 predicted, 1.90 against 1.90 with one copy) and in time for one copy (14.2 against 14.2 ms), but the ring took
0.65 ms more than the model said (11.05 against 10.4). The model predicted a token from 29.9 to about 26.8 ms; it went to 27.8. The difference is the query, key and value rows: with eight owners they got shorter (6.25 to
5.00 ms) because each owner computes half the rows, with sixteen they got **longer** (5.00 to 5.94 ms): each token asks fifteen remote owners for 128 rows of each matrix in each of the 16 layers, and the price of a message
now outweighs what the smaller ranges save. The head still shortens (1.25 to 1.16 ms).

## What it means

- **The curve goes on, with smaller steps.** Doubling the owners from four to eight made one user 14% faster than the best of four at the same total memory, from eight to sixteen 8% faster still; each step halves the experts
  in a node (512, 256, 128: 4.85 GB, 2.4 GB, 1.2 GB resident) and doubles the nodes. One user is at 36 tokens per second with 1.2 GB of experts in each machine.
- **A node can be very small.** Sixteen owners with one copy of every expert hold 0.6 GB of experts a node and run at 32.2 tokens per second on average: 1.11 times the best of four owners, which hold eight times as much in each node, and
  97% of the ring of eight with four times the memory in each node. The thesis that the work should not need a big machine gets its strongest number so far.
- **More owners now cost something in the dense part.** The query, key and value rows are asked from every owner; with sixteen that is the phase that grew. The next speed step for one user is to split those rows among
  fewer owners than the experts are spread over (eight of the sixteen, say), not another doubling of the nodes. This is a candidate, not measured here.
- **The cost is the number of nodes**: sixteen small ones, the whole quota of 64 vCPUs and twice the price an hour of the eight; for a business pilot of 20 to 30 PCs sixteen peers is within reach, for the cloud it is the limit.
- **Nothing changes by default.** The owner count is a laboratory parameter (`resident-expert-peer ... SHARDS`, the list of owners of the session peer, the job's `owners`); the placement of the second copies is still the
  ring `id % n` and the previous residue, not a placement by the memory each peer has (ADR 0071); no peer leaves.
- **Code the run found.** The trust pool of the TLS layer pinned at most eight certificates, so an owner of sixteen refused to start; it pins sixteen now (`apps/mesh-peer/src/tls.rs`, with its test). One bound of the same kind
  is left and not reached here: an owner serves at most eight different session peers during its run (`session_rpc.rs`), which matters when more than eight nodes of the ring ask at once.

## Limits

One CPU family, three repetitions, and the references are from other campaigns (PERF-122 the same day, PERF-121 the same day, PERF-116 the day before; the node type repeated within 0.4% there, the two ring runs here agree
within 0.6%, but the comparison is not paired). Sixteen nodes in one availability zone and one cluster placement group. The owner count must divide the width (2,048) and the vocabulary (50,304): 4, 8 and 16 do. The speed of a user
alone is measured; several users on the ring are not. No owner departed. 27.3 minutes from launch to verified cleanup (compute, disks and endpoints at most USD2.39); two launches before it stopped earlier and left nothing: the
answer of the staging job (fifteen archives with the same 55 dense file names each, 26,000 characters) was cut at the 24,000 characters remote-command service returns (17.7 minutes of sixteen nodes, at most USD1.54), and the owners would not start because
the TLS trust pool pinned at most eight certificates (17.8 minutes, at most USD1.56). The three launches cost at most USD5.49 of compute, disks and endpoints. The credit gate was checked before each launch (USD114.29 remaining, estimated
unposted spend USD50.16 to USD53.09, campaign at most USD13.53); billing is not final and this is not an invoice. Cleanup verified for all three launches: no instance, no volume, no stack, temporary role deleted.
