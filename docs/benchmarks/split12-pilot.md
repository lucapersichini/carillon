# The 12-bit split layout on the four-peer resident pilot

2026-10-31, thirteenth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-103](performance-index.md). [PERF-102](split12-layout.md) measured the layout's kernel on real experts and
[ADR 0069](../adr/0069-resident-split12-layout.md) decided to adopt it, but only after the real pilot had confirmed it
end to end. This campaign runs that pilot: four peers generate text from the original BF16 OLMoE checkpoint with the
weights kept as the original words and with the 12-bit split layout, everything else equal. Machine-readable summary:
[split12-pilot-results.json](split12-pilot-results.json); raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` nodes (Intel Xeon Platinum 8375C, 4 vCPU, 32GiB), the original BF16 checkpoint (13.84GB)
copied from the owned bucket, converted into one shard per peer (256 experts each, 3.22GB of BF16 words) and a quarter of
the vocabulary head per peer; persistent TLS connections, pipelined expert requests, the vocabulary head split over the
four peers (all product defaults); kit revision `280d0bc`. Each round generates 32 tokens from one of three prompts with
16 sessions leased. Four settings, each repeated six times in a rotating order so that every setting meets every prompt
twice:

| Setting | CPUs of the coordinator and of each owner | Expert threads | Weights in memory |
|---|---:|---:|---|
| A | 2 | 2 (default) | original words |
| B | 2 | 2 (default) | 12-bit split layout |
| C | 4 | 4 (laboratory override) | original words |
| D | 4 | 4 (laboratory override) | 12-bit split layout |

At the time of the run the layout was selected per process by a laboratory switch (`MESH_LAB_RESIDENT_LAYOUT=split12`,
owned Linux pilot node only; the job refuses a run in which a process does not report the requested layout, or in which
the split form was not applied). The coordinator also owns a shard. Twenty-four rounds plus four single-node controls
(28 samples, 896 predictions) are checked against an independent F32 reference.

## Result 1: the output does not change

For every prompt, the 32 per-step logit hashes (SHA-256 of the exact little-endian logits) are the same in all eight
rounds that used it, whatever the layout and the thread count, and so is the generated text. The independent F32
reference accepted all 28 samples. Layout and threads change time, not a bit of the result.

## Result 2: time per token

Mean of six rounds (range in brackets); tokens per second is 32 divided by the wall time of the round.

| Setting | Wall time of 32 tokens | Tokens per second | Against the original words |
|---|---:|---:|---:|
| A: 2 CPUs, original words | 2,860ms (2,797-2,954) | 11.19 | |
| B: 2 CPUs, split layout | **2,290ms** (2,238-2,333) | **13.98** | **-19.9% time, +24.9% tokens/s** |
| C: 4 CPUs, original words | 2,611ms (2,551-2,655) | 12.26 | |
| D: 4 CPUs, split layout | **2,104ms** (2,060-2,198) | **15.21** | **-19.4% time, +24.1% tokens/s** |

The ranges do not overlap in either pair, and the gain is the same for the three prompts (-20.2%, -20.1%, -19.6% with
two CPUs; -19.2%, -18.4%, -20.7% with four). It is about 60% of the kernel gain of PERF-102 (-34% from memory), as it
should be: a token also spends time in attention, the router, the wire and the dense side.

## Result 3: memory

Peak resident set of the process (the owners have an 8GiB limit and no swap):

| | Original words | Split layout | |
|---|---:|---:|---:|
| Each owner | 3,196MiB | 2,476MiB | -22.5% |
| Coordinator (dense weights and its own shard) | 4,239MiB | 3,366MiB | -20.6% |

The layout was applied to 764-769 matrices of each owner (its 768 expert matrices and the rows of its head quarter) and
saved 807-812MB of the 3.22GB of BF16 words of its shard (a quarter); in 5 matrices of one owner the 2% limit on tiles
with an escaped weight kept the original words. The coordinator kept 801 matrices in the split layout (its shard and the
`o` and `v` projections of 16 layers, 919MB saved) and 32 as original words: the `q` and `k` projections, as ADR 0069
decided. `payload_bytes` still reports the logical 3.22GB, which is what cache admission and the shard budget use, so the
memory above is what a peer actually needs, not yet what the planner reserves.

## Result 4: what it costs at load

The shard preload (read and SHA-256 check of every expert file, building of the tensors, derivation of the layout and a
warm-up execution) takes 10.2s with the layout against 5.0-5.4s with the original words: the derivation costs about 19ms per 12.6MB expert, single threaded and not
yet optimized (it is done once per process and was not on the generation path measured above). With the cache-miss path
of an owner that loads experts on demand it would add that time to each load.

## Limits

One campaign, four nodes of one instance type in one region, three prompts of 32 tokens and six repetitions per setting;
the gain is the difference of means inside the campaign, not against earlier campaigns (the best setting before this
campaign measured 11.8 tokens/s and the same setting 12.26 here, so campaigns differ by a few percent). Linux nodes only; the layout is OS
independent but no Windows end-to-end run was made. Load time doubles and the derivation is single threaded (a
threaded, vector derivation brought it back to +0.95s, [PERF-104](split12-capacity.md)). The planner
and the cache still reserve the logical size, so the capacity gain is not yet visible to them. The campaign ran 48.0
minutes from role creation to verified cleanup (compute upper bound about USD0.85 plus storage); the free-credits ceiling
was checked before launch (USD132.32 remaining; reserve for spend not yet posted USD41.28, the sum of the recorded upper
bounds of the 21 campaigns since 2026-10-29, replacing the earlier full-envelope reserve); billing is not final and this
is not an invoice. Cleanup verified: no instance, no volume, no stack, temporary role deleted.
