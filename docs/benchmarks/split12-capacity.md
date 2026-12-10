# What the split layout buys in capacity, and what the faster derivation costs at load

2026-10-31, fourteenth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-104](performance-index.md). [PERF-103](split12-pilot.md) showed that the 12-bit split layout makes a peer's shard
occupy a quarter less memory, but the cache that bounds a peer's memory went on counting the plain size, and the
derivation of the layout doubled the shard preload (10.2s against 5.0-5.4s). Two changes followed:
[ADR 0070](../adr/0070-cache-accounts-resident-bytes.md) (the cache accounts the bytes an expert really occupies, and a
resident shard is admitted at the size it is expected to occupy) and a derivation on threads and vector instructions.
This campaign runs the four-peer pilot again to check both. Machine-readable summary:
[split12-capacity-results.json](split12-capacity-results.json); raw files stay in ignored local storage.

## What was run

The pilot of PERF-103 (four non-interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)`, Intel Xeon Platinum 8375C, 4 vCPU; original BF16 OLMoE checkpoint
converted into one shard of 256 experts per peer; persistent TLS, pipelined expert requests, row-sharded vocabulary
head; 32 tokens per round, three prompts), kit revision `f1ee401`, with the split layout now the default. Each setting
repeated six times in a rotating order:

| Setting | CPUs per peer | Expert threads | Weights in memory | Decoded-payload budget of each peer |
|---|---:|---:|---|---:|
| A | 4 | 4 | original words (laboratory override) | 3,072MiB (the logical size of its shard) |
| B | 4 | 4 | split layout (default) | 3,072MiB |
| C | 4 | 4 | split layout | **2,400MiB** (22% below the logical size) |
| D | 2 | 2 (default) | split layout | 2,400MiB |

The budget of C and D is a laboratory setting of the pilot job (2,048-3,072MiB), applied to the coordinator, which
owns a shard too, and to the three other peers. The job refuses a run in which a peer does not report the layout it was
asked for, or in which its shard does not occupy at most 80% of its plain words (split layout) or exactly its plain
size (original words). Twenty-four rounds plus four single-node controls (28 samples, 896 predictions) are checked
against an independent F32 reference.

## Result 1: the output does not change

For every prompt the 32 per-step logit hashes are the same in all eight rounds that used it, whatever the layout, the
thread count and the budget, and the independent F32 reference accepted all 28 samples.

## Result 2: capacity

| Setting | Budget | Each peer's shard in memory | Of its logical size | Peak resident set of an owner |
|---|---:|---:|---:|---:|
| A: original words | 3,072MiB | 3,072MiB | 100% | 3,196MiB |
| B: split layout | 3,072MiB | 2,311MiB | 75.2% | 2,477MiB |
| C: split layout | **2,400MiB** | 2,311MiB | 75.2% | 2,477MiB |
| D: split layout, 2 CPUs | 2,400MiB | 2,311MiB | 75.2% | 2,477MiB |

With a budget 22% below the logical size of its shard, every peer admitted its 256 experts without an eviction and served
all rounds, at the speed it has with the full budget. The shard occupies 75.18-75.34% of its plain size (2,421-2,427MB
of 3,221MB), against 76% planned, so about 86MiB of the 2,400MiB are left. At 9.0MiB per expert, plus the full reservation
of 12MiB for the last one that the eviction rule needs, the full 3,072MiB would hold about 339 experts and the 2,400MiB
about 265, against 256 for the original words at 3,072MiB: a third more experts in the same budget. A peer with the original words and the same budget would have been
refused at admission; that refusal is checked by a test of the catalog (the cloud run does not repeat it, because a
refused peer ends the round). In some owners the 2% escape limit kept 5 expert matrices as original words, which the
planning margin absorbs.

## Result 3: time per token

| Setting | Wall time of 32 tokens | Tokens per second | Against the original words (A) |
|---|---:|---:|---:|
| A: 4 CPUs, original words | 2,653ms (2,539-2,782) | 12.07 | |
| B: 4 CPUs, split layout | **2,086ms** (2,001-2,174) | **15.36** | -21.4% time, +27.3% tokens/s |
| C: 4 CPUs, split layout, 2,400MiB | 2,101ms (2,019-2,156) | 15.23 | -20.8% time, +26.2% tokens/s |
| D: 2 CPUs, split layout, 2,400MiB | 2,251ms (2,155-2,341) | 14.23 | |

Lowering the budget costs no time (B against C: +0.7%, inside the spread). The gain over the original words (-21%)
repeats PERF-103 (-19.4% to -19.9%).

## Result 4: load time

Median shard preload of the coordinator (read and SHA-256 check of 256 expert files, building of the tensors,
derivation of the layout and a warm-up execution of each):

| | Original words | Split layout, derivation of PERF-103 (mean of six) | Split layout, derivation of this campaign (median of six) |
|---|---:|---:|---:|
| 4 CPUs | 5.08s | 10.14s | **6.03-6.08s** |
| 2 CPUs | | 10.19s | 6.16s |

The derivation now adds 0.95s to the preload of 256 experts (3.7ms per expert) instead of 5.2s (20ms): the planes are
no longer zeroed before being written, the high bytes are counted by four threads, and the tiles are derived 32 weights
at a time on up to four threads. (The laboratory, loaded, laptop went from 35ms to 15ms per expert; the cloud node has
quicker thread starts and page faults.)

## Limits

One campaign, four nodes of one type in one region on Linux, three prompts of 32 tokens, six repetitions per setting;
differences between settings are differences of means inside the campaign. The capacity check lowers the budget of a
peer that serves a fixed shard of 256 experts; it does not run a larger model or a shard of more experts, and the
scheduler still places experts by identifier, not by bytes. The planning estimate (76%) and the 2% escape limit come from
one model. The derivation uses up to four threads for the time of the preload, which a peer that loads experts while it
serves would take from its kernels. The campaign ran 44.5 minutes from role creation to verified cleanup (compute upper
bound about USD0.75 plus storage); the free-credits ceiling was checked before launch (USD132.32 remaining; reserve for
spend not yet posted USD44.11, the recorded bounds of the 22 campaigns since 2026-10-29); billing is not final and this
is not an invoice. Cleanup verified: no instance, no volume, no stack, temporary role deleted.
