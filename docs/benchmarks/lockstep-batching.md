# What serving several sessions in lockstep buys on the four-peer pilot

2026-10-31, fifteenth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-105](performance-index.md). [ADR 0072](../adr/0072-lockstep-batching.md) makes N sessions advance one token each,
together: the dense projections and the vocabulary head take the N rows of a step at once, each expert runs once per layer
over the tokens that chose it, and the owners receive one request per expert (or per block of head rows) with all its rows.
This campaign runs the pilot of [PERF-104](split12-capacity.md) with everything at its default and measures what that
does to the speed of the pilot and to the output. Machine-readable summary:
[lockstep-batching-results.json](lockstep-batching-results.json); raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` (Intel Xeon Platinum 8375C, 4 vCPU, 32GiB), original BF16 OLMoE converted into one shard of 256
experts per peer, persistent TLS, pipelined expert requests, row-sharded vocabulary head, the split layout (default),
4 CPUs and 4 expert threads in every peer, a decoded-payload budget of 2,400MiB in each, kit revision `63b6472`. Five
settings, four repetitions each in a rotating order (20 rounds), 32 generated tokens per session:

| Setting | What runs |
|---|---|
| 0 sessions | the single-stream generation of the earlier campaigns (control) |
| 1, 2, 4, 8 sessions | `resident-batch-generate`: that many prompts of a list of eight generated in lockstep; the first three are the prompts of the earlier campaigns |

After each batch, still in the same process and on the same peers but outside the timed window, every prompt is generated
alone and its tokens and 32 per-step logit hashes are compared with those of the batch. Four of the single-stream rounds
(the three shared prompts) are checked against the independent F32 reference. Prefill is not batched: each prompt is
prefilled on its own before the lockstep steps, inside the timed window.

## Result 1: the output does not change

All 60 session-runs of the 16 batch rounds (1, 2, 4 and 8 sessions, four times each) gave the same tokens and the same 32
per-step logit hashes as the same prompt generated alone. For the three prompts that the earlier campaigns use, every batch
session (52 comparisons) has the same hashes as the single-stream rounds, which the independent F32 reference accepted (4
samples, 128 predictions); a prompt has the same hashes in every batch size. The other five prompts are checked against
their own single-prompt generation only, not against the independent reference. No session ended early: all generated 32
tokens.

## Result 2: speed

Median of four rounds (range in the results file; the spread of the wall time inside a setting is at most 1.1% for the batches and 4.9% for the single stream):

| Sessions | Wall time | Tokens per second (all sessions, prefill included) | Against single stream | Decode only, tokens per second | Against single stream | Time of one lockstep step (one token for each session) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 (single stream) | 2,047ms | 15.64 | | 17.29 | | 58ms |
| 1 (batch path) | 2,031ms | 15.76 | +0.8% | 17.27 | -0.1% | 58ms |
| 2 | 3,268ms | 19.59 | +25.3% | 22.47 | +30.0% | 89ms |
| 4 | 5,975ms | 21.42 | +37.0% | 25.01 | +44.7% | 160ms |
| 8 | 11,250ms | 22.76 | +45.5% | 27.68 | +60.1% | 289ms |

A batch of one costs nothing over the single stream (inside the spread). Serving eight sessions together produces 1.46
times the tokens per second of one, 1.60 times if only the decode steps are counted, but a step that serves a session takes
five times as long (289ms against 58ms): each user waits longer for every token. In machine time per generated token,
64.0ms for one session falls to 51.1, 46.7 and 43.9ms for 2, 4 and 8.

## Result 3: where the time goes

Median wall time split into what the lanes' expert dispatch took, the vocabulary head, and the rest (embedding,
attention, the dense projections, the router, the combination of the experts; prefill included in all three):

| Sessions | Expert dispatch | Head | The rest | Per generated token: dispatch / head / rest |
|---:|---:|---:|---:|---:|
| 1 (single stream) | 998ms | 63ms | 976ms | 31.2 / 2.0 / 30.5ms |
| 2 | 1,704ms | 99ms | 1,466ms | 26.6 / 1.5 / 22.9ms |
| 4 | 2,961ms | 194ms | 2,817ms | 23.1 / 1.5 / 22.0ms |
| 8 | 5,191ms | 378ms | 5,682ms | 20.3 / 1.5 / 22.2ms |

The part that shrinks per token is the expert dispatch (-35% at 8 sessions: fewer, larger requests, and experts shared by
several tokens) and the rest (-27%); the head, which was small, falls by a quarter. The experts that a layer asks for are
fewer than the tokens times eight:

| Sessions | Expert runs per layer step | Distinct experts asked | Tokens per expert run | Uniform-routing estimate of ADR 0072 |
|---:|---:|---:|---:|---:|
| 2 | 16 | 15.0 | 1.07 | 15.0 |
| 4 | 32 | 25.5 | 1.26 | 26.5 |
| 8 | 64 | 38.5 | 1.66 | 42.0 |

Real routing shares a little more than uniform routing does, and the expert weights are still read 60% as many times as
without batching at 8 sessions. The "rest" grows 5.8 times for 8 sessions, and the head 6.0 times: the dense work is
barely amortized by the extra rows in this implementation (the kernel decodes a weight once for two rows, so decode work
per row falls by half at most, and attention, router and combination stay per token). That is a reading of the
numbers, not a measurement of the kernel under batches. Prefill is serial: 235, 255, 254 and 286ms per session, which is
2.3s of the 11.2s at 8 sessions.

## Result 4: memory

The peers are unchanged by batching: each owner holds its shard at 2,422-2,427MB (75.2-75.3% of its logical 3,221MB), no
eviction in any round, and the coordinator's peak resident set grows from 3,366MiB (single stream) to 3,380, 3,411 and
3,476MiB for 2, 4 and 8 sessions (about 15MiB per added session: the caches and the rows of a step). Shard preload is
5.7s in the 8-session and single-stream rounds (5.69-5.73s).

## What this means

Lockstep batching is a throughput lever for a mesh with several users at once, not a speed lever for one user: eight sessions
together make 46% more tokens per second than one (60% in decode), while each session's token takes five times as long.
Most of the machine time per token is still dense work and the vocabulary head, which this implementation does not amortize
well. The next candidates the data point to are a batched prefill (a fifth of the wall at 8 sessions), a projection kernel
that decodes a weight once for more than two rows, and (ADR 0066 stage 2) moving the query, key and value projections to the
peers; none is built.

## Limits

One campaign, four nodes of one type in one region on Linux, eight short prompts of 32 tokens, four repetitions per setting;
differences between settings are differences of medians inside the campaign (comparison with PERF-103 and PERF-104 is
not valid: a different launch has different nodes). All sessions of a batch start together, have the same length and none
reaches an end-of-text token, so no session leaves a batch and nothing is admitted while it runs; batches above eight sessions
(the wire allows 16) were not run; the coordinator's CPU is a laboratory setting (4 CPUs); the independent F32 reference
covers three of the eight prompts; no Windows end-to-end run (the code is OS independent and its tests run on Windows).
Three earlier launches of this campaign were stopped by errors of the laboratory supervisor and job, none by the product
code: an archive-size bound too low, owners with sixteen session leases (a lease is one persistent connection of at most
256 requests, and a batch checked against each prompt alone sends the requests of several generations, so the owners now
accept up to 256 leases), and a connection reset while uploading the runtime archive. Their results were not used, their
stacks and temporary roles were deleted, and they ran 43.7 minutes in total (compute upper bound about USD0.73). The
campaign itself ran 39.1 minutes from role creation to verified cleanup (compute upper bound about USD0.66 plus storage);
the free-credits ceiling was checked before launch (USD129.71 remaining; reserve for spend not yet posted USD53.66, the
recorded bounds of the 26 campaigns since 2026-10-29); billing is not final and this is not an invoice. Cleanup verified: no
instance, no volume, no stack, temporary role deleted.
