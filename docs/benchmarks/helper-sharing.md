# Are the users waiting for the helper threads of the owners?

2026-11-01, twentieth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-110](performance-index.md). [PERF-109](core-separation.md) showed that the speed of each user does not divide because cores
are shared: the owners use 1.8-2.2 of their four CPUs with four users while the dispatch of each user takes twice as long. The
candidate left in the code was the three helper threads that the row-parallel kernels of an owner share between all its connections:
they take the chunks of the projections in arrival order, so a request could queue behind chunks of other users while its own
connection thread sat idle. This campaign tests that, on the same mesh as [PERF-108](mesh-users.md). Machine-readable summary:
[helper-sharing-results.json](helper-sharing-results.json); raw files stay in ignored local storage.

## What was run

The change ([ADR 0074](../adr/0074-callers-do-not-queue-behind-helpers.md)): a caller that does not find a helper free computes that
chunk of the projection itself, instead of queueing behind other callers' chunks. Same chunks, same arithmetic, so every result is
bit-identical (tests with six callers at once, with the helpers marked busy, and in the queueing mode). Locally, in a measurement of
projections over matrices that do not fit in the caches, four callers at once made 40% more projections per second (9,276 against
6,648) and one caller was unchanged.

The cloud A/B: four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (four cores, DDR5), original BF16 OLMoE, one shard of 256 experts per node, persistent
TLS, split layout, kit revision `d722353`; the mesh of PERF-108 (eight connection threads per owner, one to four users on different
nodes, 32 tokens eight times in a row, all starting at the same instant, three repetitions per size). Two phases on the same nodes:
first the owners with the new hand-off, then the owners restarted with the queueing of before (`MESH_LAB_HELPER_QUEUE=1`, which the
job checked in the owner's report). The new hand-off ran first so that anything the nodes gain from running for a while favours the
old one. 24 rounds, 60 user runs; every node was watched during every round as in PERF-109.

## Result 1: the output does not change

All 60 user runs have the 32 logit hashes of the same prompt in the single-stream campaigns, in both phases. No owner reported a
failed session.

## Result 2: the speed does not change either

Median tokens per second of each user (range in brackets):

| Users at once | New hand-off | Queueing as before | New over before | Total of the mesh, new |
|---:|---:|---:|---:|---:|
| 1 | 21.73 (20.99-22.00) | 21.86 (21.10-22.17) | 0.99 | 21.73 |
| 2 | 17.45 (16.81-17.76) | 17.48 (16.94-17.96) | 1.00 | 34.95 |
| 3 | 14.93 (14.29-15.24) | 14.80 (14.32-15.05) | 1.01 | 44.86 |
| 4 | 12.91 (12.60-13.16) | 12.74 (12.48-12.99) | 1.01 | 51.61 |

The difference is between -0.6% and +1.3%, inside the spread of each size. The owners keep the same number of CPUs busy with four
users (1.71 and 1.69), the dispatch per token is 47.2ms and 49.0ms, and both phases reproduce PERF-108 (21.96, 17.43, 14.60, 12.62)
within 3%. So **the three helper threads were not what the users waited for**, and the change is not adopted
([ADR 0074](../adr/0074-callers-do-not-queue-behind-helpers.md), reverted in the next commit).

## What this leaves

Two causes have now been tried and refuted on the real mesh: cores shared by owner and session peer (PERF-109) and the queueing of
the owners' kernel helpers (this campaign). What the data of the three campaigns say about the cause, without proving it:

- The owners are idle half of the time on average, never held back, and spend the same CPU time per token whatever the number of users
  (PERF-109). So the extra time is not computing more and not waiting for a core.
- One more user adds 0.49ms per layer to the dispatch of everybody (1.48, 2.00, 2.48, 2.95ms per layer for one to four users). One
  more user also adds, to every owner, two experts per layer on average, about 19MB in the split layout; 19MB in 0.49ms is about
  39GB/s, which is what a node reads at its best (33GB/s in PERF-106/107, 41GB/s for the kernel on the laptop). That is the
  arithmetic of requests that arrive together (the users start at the same instant and run the same cadence) and are served at the
  memory bandwidth of the node one burst after the other, with the owner idle between bursts. **[PERF-111](staggered-start.md)
  tested the arriving-together part and refuted it** (spread starts change nothing and the users are never in step); what it
  confirmed is the other half, that the owner serves the calls of all its users as one shared server at about the node's bandwidth.
- If that is the cause, the speed of each user is limited by bytes: a token reads about 1.83GB (PERF-107), four nodes read about
  72 tokens per second in total at best, and the ways to keep the speed of each user as users grow are fewer bytes per token (the
  split layout took 25%; reading an expert once for several users at the same moment, as in lockstep batching, is the open one) or
  more nodes (replicas of the mesh), not a scheduling change inside an owner.
- What would prove it was users that do not start together (PERF-111: no change, so the bursts were not the reason) or the same mesh
  with the plain layout, whose experts are a third larger.

## Limits

One campaign, four nodes of one AMD type in one region on Linux, three prompts of 32 tokens, three repetitions per size and phase; at
most four users, one per node; the owners are a laboratory loop. The second phase ran after the first on the same nodes. The
explanation in "What this leaves" is arithmetic from earlier campaigns, not a measurement of this one. An earlier launch of this
campaign failed before any round: the cloud login session expired while the nodes were being staged, the supervisor could not delete the
stack, and the nodes and the stack ended at their own deadline; the cleanup was run by hand after a new login and verified (about
USD1.4 of compute without data, not part of the figures). The campaign itself ran 42.0 minutes from launch to verified cleanup
(compute upper bound about USD0.85); the free-credits ceiling was checked before launch (USD128.13 remaining, spend not yet posted
estimated at USD32.25, new campaign at most USD5.01); billing is not final and this is not an invoice. Cleanup verified: no instance,
no volume, no stack, temporary role deleted.
