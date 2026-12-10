# Can writing be made much faster? An independent review (2026-12-04)

Question: can writing (token generation) on the Qwen3.6 ring of 16 be made much better, for one user and for several?
Code read at commit e727509. Nothing in the engine or the programs was changed, nothing was run on a ring or in the
cloud. Recorded in the [performance index](../benchmarks/performance-index.md) as PERF-339; the harnesses are kept in
[writing-review](../benchmarks/writing-review/README.md).

Words used: **measured** (a run, cited), **derived** (arithmetic from measurements or from the code), **modelled** or
**simulated** (a program of this review; not a measurement), **hypothesis**.

## 1. Short answer

- **One user, short context** (measured 73.5 tokens a second in the better scenario, 61 to 74 across launches,
  [PERF-335](../benchmarks/performance-index.md), [PERF-331](../benchmarks/performance-index.md)): **1.5 times is not
  reachable within the constraints for general text.** The pass is held by two bounds that are close to each other:
  computing, and 80 synchronised sums a row over the 16 nodes. A realistic sum of the exact improvements below is about
  1.1 to 1.2 times (hypothesis: the single estimates need not add up). On text that copies the context (file rewrites,
  edits), drafts copied from the context could give 1.1 to 1.45 times on those outputs (simulated).
- **One user, long context** (16,000 tokens: 3-draft rounds 75 to 78 ms against 46 at a short context): more room than
  at a short context, 1.2 to 1.4 times is a plausible target (hypothesis, from the separate candidates of section 6).
- **Two or three users:** drafts while several write could give about 1.25 to 1.45 times at 2 users, 1.0 to 1.15 at 3
  (modelled).
- **Eight to sixteen users:** the 1 Gbit card binds (80 to 91 percent busy, derived). **1.5 times is not reachable.**
  About 1.1 to 1.3 is possible with changes that need a quality run.
- **What would make "much better" possible** (outside the constraints): section 8. Faster computing helps one user far
  more than a faster card; several users need a faster card, cheaper work a datagram and cheaper computing together.
- **Largest risk for the target PCs, larger than any gain here:** the cost of a datagram on Windows and under WSL
  ([PERF-295](../benchmarks/performance-index.md), [PERF-338](../benchmarks/performance-index.md)). No two PCs have been
  measured.

## 2. Budget of writing, per node and per written token

All at an emulated 1 Gbit/s with a switch, 4-bit wire (`int4`), 16 4 vCPU / 16 GiB (AMD EPYC 9R14), node 0. One user: drafts on
([PERF-335](../benchmarks/performance-index.md), [raw](../benchmarks/qwen36-three-ring-node0.json), scenarios
`w-chat-again` and `l16000-after-a`). Several users: as the program writes today, with the draft head idle while several
write, short contexts only ([PERF-321](../benchmarks/performance-index.md),
[raw](../benchmarks/qwen36-lanes-ring-node0.json)). Sent and received bytes are equal. A row's message is one datagram of
1,379 bytes on the wire; a sum is 6 of them (groups of four, two steps), so **a row costs 662 KB each way and 5.3 ms of
the card**. The bytes are derived from the code; for the chat they agree within 1 percent with the links' datagram counter
(76,833 datagrams for 127 tokens, the prompt's sums included).

| per written token | 1 user, short | 1 user, 16,000 tokens | 4 users | 8 users | 16 users |
|---|---|---|---|---|---|
| rows verified or read | 1.12 | 1.02 | 1 | 1 | 1 |
| sums over the ring | about 91 (89 of the pass, 1.6 of the draft head) + 1.2 argmax | about 84 + 11 attention tables | 80 | 80 | 80 |
| KB sent (= received) | about 755 | about 720 | 662 | 662 | 662 |
| card time at 1 Gbit/s, ms (with resends) | 6.0 (6.4) | 5.7 (5.9) | 5.3 (5.7) | 5.3 (5.5) | 5.3 (5.4) |
| computing, ms (wall on the node) | 11.1: layers 8.7, output head 0.5, draft head about 1.9 | about 16: layers 13.3, output head 0.5, draft head about 2.4 | 5.1 (two lanes) | 4.7 | 4.2 |
| waiting, ms | 2.3 | about 3.0 | 3.8 | 2.1 | 1.7 |
| total, ms | 13.6 | about 19.5 (steady, without the first round) | 8.9 | 6.9 | 5.9 |
| tokens a second, each / together | 73.5 | about 51 steady (42 over the first 128, measured) | 28 / 112 | 18.2 / 146 | 10.6 / 169 |
| card busy | 47% | about 30% | 64% | 80% | 91% |

A round of one user (short context, 45.5 ms, 3.34 tokens): the draft head 7.9 ms (its own sums and choices included, about 1.5 ms),
the pass of 3.74 rows 37.4 ms (mixers 16.2, experts 12.7, waiting 6.4, output head and choice 1.8). At 16,000 tokens the
pass is 58 ms on average (mixers 34.1) and the draft head about 11 ms (derived: the 24 ms mean minus the first round).

### Ceilings

| tokens a second together | 1 user, short | 1 user, 16,000 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| today (measured) | 73.5 | about 51 steady | 112 | 146 | 169 |
| card alone, computing and latency free (derived) | 166 | 175 | 189 | 189 | 189 |
| card and latency, computing free (modelled) | about 130 | not modelled | about 170 | about 175 | about 175 |
| computing alone, network free, computing as measured (derived) | about 90 | about 62 | about 200 | about 215 | about 240 |
| thread of the exchanges alone, about 55 to 60 us a row-sum (derived from the per-datagram costs of PERF-291 and PERF-303) | about 200 | about 200 | about 210 to 230 | the same | the same |

One user at a short context is at 82 percent of what its computing allows and 55 percent of what the sums' pipeline
allows. Sixteen users are at 89 percent of the card. 110 tokens a second (1.5 times) for one user is above the computing
ceiling: it needs both less computing a token and a better pipeline.

## 3. What bounds a pass: a model of the 16 nodes

[PERF-315's model](../benchmarks/qwen36-exchange-model.py) takes all nodes alike and shows 12 to 18 ms a pass less
waiting than the ring. This review wrote a discrete-event model that simulates the 16 nodes one by one (a computing thread
or two lanes, an exchange thread, a transmit queue, sums in the order the code takes them) with a random jitter on every
piece of computing ([`ring_sim.py`](../benchmarks/writing-review/ring_sim.py)). It reproduces a one-row sum alone
(165 to 180 us; ring 163 to 165) and measured passes of the layers within about 4 to 5 percent (root mean square), with a
lognormal jitter of about 0.35 a piece:

| layers' time a pass, ms | 2 users | 4 | 4 lanes | 8 | 8 lanes | 16 | 16 lanes | 1 user round of 4 rows (two launches) |
|---|---|---|---|---|---|---|---|---|
| measured | 25.8 | 34.5 | 33.4 | 59.9 | 50.7 | 112.2 | 88.3 | 36.5, 31.7 |
| model, set A (8 us latency, switch port serialised) | 25.3 | 34.7 | 33.9 | 57.4 | 47.9 | 103.1 | 90.0 | 36.3, 30.3 |
| model, set B (25 us, as the emulated card) | 26.4 | 34.4 | 32.5 | 58.0 | 45.6 | 102.5 | 89.7 | 36.4, 30.7 |

With no jitter the model falls short by up to 10 ms. **Hypothesis, supported by the fit but not measured:** most of the
unexplained waiting is nodes waiting for whichever of 16 is late at each of the 80 sums. Per-node, per-sum times have
never been recorded on the ring. Its parameters were fitted on these same passes, so agreement is not validation. Three
parameter sets are used below (A, B, and C with low jitter, which underpredicts by about 10 percent); ranges are over them.

Consequences (modelled):

- One user's round of 4 rows: computing 15 percent less shortens the pass 12 percent, 30 percent less by 20 to 23, free
  computing by about 35 (to 23 ms).
- 8 and 16 users: free computing gains almost nothing: the card binds.
- A 2.5 Gbit/s card alone: one user +1 to +5 percent, 8 users +12 to +17, 16 users +15.

## 4. Documents against the code

- **The draft head runs in split mode after any long read.** Its window equals the length the attention splits from
  (both 8,192: `DRAFT_WINDOW`, `SPLIT_ATTENTION_AFTER`; the head takes the node's `split_from` in `add_draft_share` and
  splits by the positions it holds). After a read of 8,192 rows or more the head holds the window and passes the split at
  the next row: every draft then computes 8 heads' queries and output columns and an extra table sum.
  [Optional features](../optional-features.md) says its attention "stays short"; true, but it is the split one.
- [PERF-291](../benchmarks/performance-index.md) counts 15 links a node. A ring of 16 in groups of four has 6
  (`link_distances(16, 4)`), so its estimate of what polling every link costs is about 2.5 times too high.
- The layout of a round is timed once, at start, on an empty sequence, and `time_rounds` offers sums in flight only with
  a row a part: **two parts of two rows in flight has never been timed**, and nothing is chosen again at a long context.
- The addition of a step of a sum in flight (`overlapped.rs`, `advance`) calls a closure for every value and makes a new
  vector; the blocking sum (`allreduce.rs`, `butterfly_groups`) uses a plain zipped loop. Measured on the laptop (a
  copy of both loops, one row, best of 15): **2.56 against 0.30 us a step**. Same bits either way. The model gives no gain
  at 1 Gbit/s; it matters only where the exchange thread binds.
- The draft head's input matrix stays BF16 under the integer stack (`with_integer_stack` converts only its layer).
- The emulated card limits only what a node sends; a switch port that serialises what three partners send at once is not
  modelled. All ring figures are of the emulation.
- All writing figures are greedy. With sampling at a temperature the drafts would be taken less often; not measured, and
  the ring chooses tokens by the largest logit only.

## 5. A local measurement made for this review: split against whole attention

Development laptop (Windows 11, 13th-generation Intel mobile processor), 2 threads on two performance cores (affinity
mask 5). Node 0's share of 16 of a stand-in at the real widths (8 layers, 2 of full attention; the real model has 10),
integer stack, 8-bit cache, **sums answered with zeros: computing only, the split's table sums cost nothing**. 32 rows
after the context, a row a pass, 8 pairs alternated; the mixers' time a row, ms (middle of 8). Harness and raw output:
[`split-probe/`](../benchmarks/writing-review/split-probe), `split-probe*.txt` beside it.

| context | split | whole | split minus whole, middle pair | split dearer in |
|---|---|---|---|---|
| 8,000 (split from 4,096) | 2.37 | 1.74 | +0.69 | 8 of 8 |
| 12,000 (split from 4,096) | 2.54 | 2.42 | +0.19 | 7 of 8 |
| 16,000 (split from 4,096) | 2.56 | 2.55 | -0.02 | 3 of 8 |
| 16,000 (split from 8,192) | 2.67 | 2.78 | -0.16 | 1 of 8 |
| 32,000 (split from 8,192) | 2.77 | 4.16 | -1.13 | 0 of 8 |

**Added on checking the raw output:** passes of 4 rows (read together) cross over earlier: whole is better or even
up to 8,000, the split from 12,000 on (middle pair -0.17 ms at 12,000, -0.73 at 16,000, split dearer in 1 and 0 of 8).
The split length applies to long reads too, so raising it for writing would slow their computing there unless the
program chose the two apart; the candidate below does not account for that.

On this machine, for rows computed alone (as a round's rows are), whole attention is as good or better up to about
16,000 positions; the threshold of 8,192 was chosen with the float32 cache. Times five for ten full layers: about 3.5 ms
a row at 8,000 (derived). The ring's processor has less memory bandwidth, which favours the split earlier, and the split's
table sums, which favour the whole: **the ring's crossover is not measured**. In the ring's own records a 3-draft round at
8,000 took 72 ms split from 4,096 ([PERF-335](../benchmarks/performance-index.md)) against 58 whole
([PERF-331](../benchmarks/performance-index.md)), two launches.

## 6. Candidates

"Exact" means the same tokens as today or an approximation already inside the rule. Gains are against today's program with
drafts on. None is measured on a ring.

| rank | candidate | for | estimated gain | how, confidence | effort | quality |
|---|---|---|---|---|---|---|
| 1 | Drafts while 2 or 3 users write | several | 2 users 1.25 to 1.45; 3 users 1.0 to 1.15; 4 about 1.0; 8 worse | modelled; medium at 2 | high | exact |
| 2 | Cheaper draft head | one | 1.04 to 1.08 | derived; medium | low to medium | tokens exact; acceptance to measure |
| 3 | Drafts copied from the context beside the head's | one, copying text | edits 1.05 to 1.25, rewrites 1.15 to 1.45, new text 0.97 to 1.0 | simulated; low to medium | high | exact |
| 4 | Whole attention up to about 16,000 | one and several, 8,000 to 16,000 only | 1.05 to 1.2 there | local computing, two ring launches; medium-low | very low (a scenario key) | whole attention is the reference's own |
| 5 | Draft head kept below the split after a long read | one, long context | 1.02 to 1.05 | derived; mechanism certain, size low | very low | tokens exact; acceptance to measure |
| 6 | A round's rows in two lanes, each sum sent when ready | one | 1.05 to 1.1 | modelled; low to medium | high | exact |
| 7 | Past the split, queries gathered and contexts handed to their head's owner, instead of every node projecting all 8 heads | one, 16,000 and more | 1.1 to 1.2 | derived; low | medium to high | exact on float32 messages (other order of additions) |
| 8 | Past the split, 4 rows as 2 parts of 2 in flight | one, 16,000 and more | 0.85 to 1.15, which is not known | modelled on laptop ratios; low | very low (scenario keys) | exact |
| 9 | Groups of two (not four) for passes of 8 rows and more | 8 to 16 users | 1.06 to 1.16 | modelled; low to medium | low to medium (the butterfly exists; choosing it by pass is new) | rounds a sum 4 times: **quality run needed** |
| 10 | Sums by shares in flight (built, off) | 16 users | 1.15 | measured, PERF-323 | none | **quality not checked**; declined for now |
| 11 | Fewer resends | 8 to 16 users | 1.0 to 1.05 | modelled; low (cause unknown) | medium | exact |
| 12 | 16 PCs as 2 rings of 8 when many write | 16 to 32 users | 1.25 to 1.3 at 16, 1.4 at 32; 1.0 to 1.15 at 8 | modelled; low to medium | very high; about twice the weights a PC | needs the check of an 8-ring |

### 1. Drafts while two or three users write

Each user's token and drafts go in one pass, a user's rows in order in its lane; rejected rows are taken back per user.
Modelled round, tokens a second together, today's way against 2 drafts each (parameter sets A, B, C): 2 users 67, 67, 78
against 93 to 105 with the two heads one after the other and 101 to 116 with their sums shared. The model is about 10
percent optimistic on one user's drafted rounds, hence 1.25 to 1.45. At 8 users each drafted row takes card time that a
real row would use: 13 to 28 percent worse. The application can choose by the number of writers. Before: only a
derivation ([PERF-315](../benchmarks/performance-index.md)). Cheapest test: build, check tokens on the laptop, one ring run.

### 2. Cheaper draft head

About 8 ms of a 45.5 ms round. Its input matrix (4,096 to 2,048, BF16, about 0.5 ms a row,
[PERF-300](../benchmarks/performance-index.md)) meets about 5 rows a round: about 2.5 ms. Two ways, which may be combined:
the integer kernel (about 4 times faster, noted in PERF-299, never tried); or the half that reads the next token's
embedding kept per token for frequent tokens (a table of a few tens of MB, half of that matrix saved on a hit). Both only
change drafts, never tokens; every node must compute the same. Also small: the head's vocabulary pass over a set of likely
tokens (about 1 ms a round), and the choice of a token over the ring in groups of four (4 exchanges one after the other
today, about 0.3 ms a round). Test: acceptance on the real weights with the quality job's draft variant (one machine,
about USD 2, needs the owner's go); speed needs a ring.

### 3. Drafts copied from the context

The last tokens are looked up in the context; where they were seen, more than 3 rows are drafted from what followed.
Simulation ([`copydraft.py`](../benchmarks/writing-review/copydraft.py)): the model's tokenizer; this repository's history as what an agent
writes; the draft head NOT run, its drafts right with the probabilities of [PERF-282](../benchmarks/performance-index.md),
either everywhere alike or more often where the text is a copy; rounds past 4 rows priced by the model of section 3.
Ratios against the head alone with 3 drafts:

| what is written (texts, tokens) | a 3-token lookup right | base case | the head's catch-up 2.2 ms a copied row | long rounds 25% cheaper |
|---|---|---|---|---|
| whole file rewritten (25; 53,001) | 90% | 1.28 to 1.45 | 1.13 to 1.27 | 1.54 to 1.79 |
| edit tool calls (100; 51,321) | 73% | 1.12 to 1.24 | 1.03 to 1.13 | 1.26 to 1.43 |
| new files (20; 22,000) | 13% | 0.97 to 0.99 | 0.96 to 0.98 | 0.98 to 1.00 |
| commit messages (40; 5,985) | 4% | 0.99 to 1.00 | 0.99 | 0.99 to 1.00 |

The three policies tried were close to each other; knowing exactly how far a copy holds would give at most 1.26 to 1.55
in the base case. Limits: history is not what the model writes; reasoning is prose; the share of each kind in an agent's
session is unknown (a session half prose would see about half the gain); the head's real acceptance on copied text is
unknown (in the second assumption the average for rewrites comes out above 0.88, so its baseline is faster); the engine takes at most 3 drafts today. It extends [PERF-278](../benchmarks/performance-index.md), which had no
draft head and cheaper rounds. Published, on GPUs: [AgSpec](https://arxiv.org/abs/2610.01108) (retrieval drafts for
coding agents) and [Hybrid Verified Decoding](https://arxiv.org/abs/2606.01019) (chooses at each step between a cache
draft and a model drafter). Cheapest next test, before building: on the real weights, record per position whether the head
and whether the lookup are right on editing tasks (one machine, about USD 2, needs the owner's go).

### 4, 5, 8. Long context: three things a ring run can try without new code

Scenario keys that exist: `"split_from"` (16,384 against 8,192 at about 12,000 tokens), `"draft_window"` (6,144 against
8,192 at 16,000: the head then stays whole for about 2,000 written tokens; a narrower window may lose copies,
[PERF-298](../benchmarks/performance-index.md)), and `"round_parts": 2` with `"overlap": true` and forced 3 drafts at 16,000
and 32,000 (check at rehearsal that the 4-row rounds fly). For the last, the laptop shows a mixer's row 36 percent cheaper
among two than alone at 16,000 ([PERF-332's sweep](../benchmarks/qwen36-split-write-node-sweep.txt)); modelled pass 45
to 54 ms against 55 to 63. **With half that saving there is no gain, with none it is 15 to 20 percent worse**, and on the
ring grouping rows has saved much less than on the laptop ([PERF-292](../benchmarks/performance-index.md),
[PERF-314](../benchmarks/performance-index.md)). If any wins, the application must time it at the length, not the user.

### 6. A round's rows in two lanes

Rows 0 and 1 on one thread, rows 2 and 3 on the other a stage behind, as the lanes of a long read
([PERF-329](../benchmarks/performance-index.md), which excludes rounds in the code). A node's second thread gives little to
one row shared (about 8 percent on the ring, [PERF-319](../benchmarks/performance-index.md)) and much more with rows of its
own (computing 37 percent less with several users, [PERF-321](../benchmarks/performance-index.md)). But modelled, lanes
alone shorten one user's pass by 0 to 9 percent, because the sums are taken in one fixed order and a late lane holds the
other. With messages that name their sum (as the scattered sums do) and are sent when ready: 7 to 12 percent of the pass,
6 to 9 percent of the round.

### 7. Past the split, exchange queries and contexts

At 16,000 tokens the mixers cost 9.4 ms a row against 4.3 at a short context on the ring
([PERF-335](../benchmarks/performance-index.md)). On the laptop most of the split's extra is there already at 16,000 and
barely grows to 32,000, which points to the 8 heads' projections more than to the positions read. Gathering the group's
queries and handing each head's weighted context to one node, which applies its output columns, saves about 7 of 8 of
those projections and costs about 14 KB a row and full layer on float32, about 1.1 ms of card for 10 layers (derived),
and two more steps a full layer. [PERF-271](../benchmarks/performance-index.md) set it aside as about break-even: that
holds for a token alone, where every step is waited for; with 4 rows in flight the steps are shared. Cheapest test: a
laptop timer of the projections alone on one node, then the model, before any code.

### 9 to 12. Several users

At 8 to 16 users only bytes (and, behind them, datagrams) count. Groups of two send 4 datagrams a sum instead of 6
(modelled pass: 8 users 39 to 43 ms against 45 to 48; 16 users 77 against 90) but round the sum twice more, and the 4-bit
wire already costs most of the quality budget ([PERF-264](../benchmarks/performance-index.md)). A hypothesis of the same
kind, untested: carrying each node's rounding error into the next token's sum of the same layer, as in
[Echo](https://arxiv.org/abs/2610.14277), to afford fewer bits (for instance scales every 32 values: 10 percent fewer
bytes); it needs a quality run and the state taken back with rejected drafts.

**Two rings of 8** (modelled, tokens a second together, against the ring of 16): 8 users 160 to 190 against 154 to 164;
16 users 206 to 220 against 165 to 166; 32 users 233 to 241 against 166 to 167. Each card then carries half the rows, in
4 messages a sum instead of 6. Cost: each PC holds about twice the weights (about 6 GB instead of 3.4 resident, derived
and rough), conversations must move between layouts, computing a row grows (taken as 1.9 times, an assumption). Not
looked into further.

## 7. Looked at and not worth it

- **More than 3 drafts where the head is sure.** Replay-like simulation on the certainties the ring logged
  ([PERF-292](../benchmarks/performance-index.md); a 4th draft and beyond assumed to behave as the 3rd): cap 3 gives 74.3
  tokens a second (ring: 73.5); caps 4 to 7 give +3 to +5 percent if a further draft costs 7 ms, 0 to -3 at 9.6, -3 to -9
  at 12 (at the gate's present threshold).
- **A pipeline of 4 stages, each a group of 4** (80 sums a row become 20 of one step): modelled 122 to 145 tokens a
  second at 8 users and 165 to 187 at 16, against 146 and 169 today; computing then binds and a token crosses 4 stages.
- **Lossless coding of the 4-bit wire:** entropy of synthetic values (normal to heavy-tailed) allows 5 to 11 percent
  fewer bytes at best; the real sums were not looked at.
- **2 parts of 2 rows at a short context:** modelled 14 to 24 percent worse; matches [PERF-285](../benchmarks/performance-index.md).
- **Groups of two for one user:** no gain in a round, a token alone slower (modelled).
- **A multicast of each partial to all:** every node would then receive 15 vectors instead of 6 (derived).

## 8. What would have to change (outside the constraints)

Modelled, against today, with all else as is (for one user the draft head's own work is scaled by assumption):

| change | 1 user | 8 users | 16 users |
|---|---|---|---|
| 2.5 Gbit/s card | 1.03 to 1.05 | 1.12 to 1.17 | 1.15 |
| computing a row halved, 1 Gbit/s | 1.4 to 1.5 | 1.04 to 1.1 | 1.03 |
| 2.5 Gbit/s and computing a third less | about 1.5 | 1.2 to 1.27 | 1.18 |
| 2.5 Gbit/s, computing a third less, and a cheaper exchange thread (batched receives, the plain addition) | not run | 1.5 to 1.56 | 1.5 |
| 10 Gbit/s with the last two | not run | 1.5 to 1.6 | 1.5 |

So: **much better for one user** needs faster computing (faster PCs or memory, or a kernel well beyond today's; the
integer kernel is already at the rate of its instructions, [PERF-326](../benchmarks/performance-index.md)). **Much better
for several users** needs the card, the computing and the exchange thread's work together, or more PCs.

**The target PCs.** The processors measured are cloud Zen 4. If office PCs compute faster, one user would move toward
the table's second row and the card would matter more. In the other direction, on the one laptop measured a send call
costs 24 to 40 us under Windows against about 3 on the ring: derived about 24 to 29 tokens a second for one user on such
PCs ([PERF-295](../benchmarks/performance-index.md)), and long sums stop under a mirrored WSL there
([PERF-337](../benchmarks/performance-index.md), [PERF-338](../benchmarks/performance-index.md)). A row is 960 datagrams
sent and received a node: whatever the two PCs of the prepared kit cost a datagram will set the writing speed.

## 9. First steps recommended

1. **Two PCs with the prepared kit** (no cloud cost): the cost of a datagram, natively and under WSL, decides whether
   any ring figure carries over.
2. **One ring run, only scenario keys** (about USD 1.5 to 2, the owner's go): candidates 4, 5 and 8; alternate A and B in
   one launch; record per-node, per-sum times if a timer can be added first, which would test the jitter hypothesis.
3. **One machine run of the quality job** (about USD 2, the owner's go): the head's and the lookup's acceptance on editing
   tasks (candidate 3), the head with its input matrix on the integer kernel (candidate 2), and, if several users matter
   most, the quality of groups of two (candidate 9) in the same run.
4. Then build by the answer to "who is waiting": 2 to 3 users, candidate 1; one agent user on long code, candidates 2, 3
   and 7.

## 10. Not verified

Anything on a ring; the quality of any change; per-node jitter; the cost of rounds above 4 rows; the draft head's
acceptance on edits or with sampling; the share of the exchange thread's time that is work, during writing, on the ring;
the cause of resends; the processors and cards of the target PCs; two PCs. The model of section 3 is fitted, holds no
operating-system effects beyond a wake-up cost and a jitter, and does not model the split's table sums.

The programs of this review are in [writing-review](../benchmarks/writing-review/README.md).

Other work read: [PipeInfer](https://arxiv.org/abs/2407.11798) and [SpecPipe](https://arxiv.org/abs/2504.04104)
(speculation that fills idle pipeline stages; this ring's tensor split leaves no stage idle),
[compression of tensor-parallel messages](https://arxiv.org/abs/2411.09510), and
[a faster all-reduce for decoding](https://arxiv.org/abs/2511.09557) (GPU interconnects). All read in summary only.
