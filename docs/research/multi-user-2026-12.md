# Several users on the Qwen3.6 ring (2026-12-02, measured 2026-12-03)

**Status: steps 1 and 2 of the plan are built and measured on the ring of 16; steps 3 and 4 are not built.** The estimate below was DERIVED before the measurement and is kept as it was; what was measured is in the next section. Before steps 1 and 2 `qwen-ring-node` held one conversation: another one meant reading it again, or saving and loading it on each node's disk (PERF-273: 262,144 tokens, 213 MB a node, saved in about 1 s with split attention and the int8 cache).

## Measured on the ring of 16 (2026-12-03, PERF-314)

Emulated 1 Gbit/s, 4-bit wire, short contexts (33 to about 430 tokens), a row a user, **no draft head while several write** ([PERF-314](../benchmarks/performance-index.md)):

| Users writing at the same instant | Tokens a second each | Together | The earlier estimate, each |
|---|---|---|---|
| 1 (drafts; chat / code) | 67 to 70 / 53 | the same | 65 to 69 |
| 2 | 29.8 | 59.6 | about 33 to 36 |
| 4 | 20.4 | 81.6 | about 24 |
| 8 | 13.1 | 105.1 | about 15 |

Rows grouped in one or two parts were slower (8 users: 8.2 and 10.1 each): the computing saved is less than the waiting added.

**Later the same day (PERF-317, one launch, a row a part):** with the waits at the full attention and the draft head's reading of the others removed, 4 users 27.1 tokens a second each (108 together), 8 users 15.7 (126; the earlier way 12.3 in the same launch), 16 users 8.0 (128), and 9.2 (147) with their rows in two parts and the sums by shares (quality not measured). Long contexts and long prompts read beside others' writing are NOT measured.

**With lanes (PERF-321, one launch, a row a part):** 2 users 36.9 tokens a second each (74 together), 4 users 28.0 (112), 8 users 18.2 (146), 16 users 10.6 (169); lanes are on. The network is now the limit. **The sums by shares in flight** (PERF-322, PERF-323) paid only with 16 users in eight parts (180 tokens a second together, 11.2 each; quality not measured), nothing with 4 and 8.

## The requirement

Several people at once, keeping as far as possible one user's speed; a small loss is accepted while it stays usable. The ring's compute is the accepted limit (no extra cores of the PCs).

## What the measurements say

All on 16 4 vCPU / 16 GiB (AMD EPYC 9R14), emulated 1 Gbit/s, 4-bit wire ([PERF-306](../benchmarks/performance-index.md), [raw](../benchmarks/qwen36-ab-ring-node0.json)):

| Measured | ms |
|---|---|
| A round of 1 row (a token alone) | 22.9 to 23.9 |
| A round of 2, 3, 4 rows with the draft head's work (1, 2, 3 drafts; sums in flight together) | 34.7 to 36.9, 43.3 to 44.3, 50.7 to 52.2 |
| A pass of 1,024 rows while reading | about 6,400 to 6,700 (about 155 tokens a second) |
| A sum of 1, 2, 4, 32, 256 rows alone (80 sums a pass) | 0.157, 0.266, 0.440, 2.10, 13.5 |

A row of another user costs about what a drafted row costs: the same sums and the same weights, with its own state. The draft head's part of a drafted round (about 4 to 9 ms) is not paid by plain rows of other users.

## Estimate (derived)

| Users writing at the same instant | Tokens a second each | Together |
|---|---|---|
| 1 (measured, drafts) | 65 to 69 | 65 to 69 |
| 2 | about 33 to 36 | about 70 |
| 4 | about 24 | about 95 |
| 8 | about 15 | about 120 |
| 16 | about 9 | about 140 |

The ceiling is the ring's computing: about 150 to 160 rows a second (what a 1,024-row pass reaches). Model: a pass of 1, 2, 3, 4 rows 23, 30, 37, 42 ms (the rounds above less the head's work), then about 6 to 6.5 ms a row. Not in it: the cost of switching between the states, the effect on caches of rows of different conversations, longer contexts. **More users at one user's speed need more rings** (a second ring of 16 doubles the total).

People connected are not people writing at once: chat users mostly read and type; agents write more steadily.

## Reading is the harder part

A prompt is read at about 150 tokens a second by the whole ring: a 4,000-token file takes about 27 s, a 20,000-token context over two minutes. With several users a long read must be cut into pieces between the writing rounds, or one user's paste stops everybody. A conversation that stays in memory is not read again.

## Memory per conversation, per node

About 4 MB of linear layers' states (30 layers of about 131 KB) and the attention's cache: tens of MB for a conversation of a few thousand tokens, about 0.2 GB at 262,144 tokens (split attention, int8 cache, PERF-273). A node holds about 2.9 GB at load, so several conversations fit a 16 GB PC (not measured).

## What the estimate takes for granted (added the same evening, PERF-310)

The table above takes the rows of different users to cost what drafted rows cost on the ring, computed a part at a time, and the node's two computing threads as they work today. Both are probably improvable:

- **Rows grouped in one pass share the reading of the weights:** on a laptop node a row in a pass of 16 to 32 costs about half a row alone ([PERF-310](../benchmarks/performance-index.md)). On the ring, two to four drafted rows in one message did not share computing ([PERF-292](../benchmarks/performance-index.md)); why is not known (the drafts' way back to a saved state is a suspect, not shown).
- **The second thread adds almost nothing to a token alone** (7 to 8 percent on the laptop; on the ring one thread wrote as fast as two). A token alone reads about 100 MB of weights, which on our cloud nodes takes about one thread's 9 ms (derived).
- **Sums of different groups of users could travel at once** (1 Gbit/s is far from full).

If the three held on the ring, 8 users might write about 20 to 30 tokens a second each instead of about 15. **That was a hypothesis, and the first of the three did not hold on the ring** (PERF-314: grouped rows are slower; 8 users 13.1 each with a row a part). The second thread and sums of different groups travelling at once were not tried.

## Plan

1. **Many conversations in memory, taking turns. BUILT** ([PERF-311](../benchmarks/performance-index.md); `{"conversation": k}` in `qwen-ring-node --converse`): each node keeps N conversations' states and caches and changes between them without reading again (under 1 ms, local). Same total speed as one user. Checked: each conversation writes, to the byte of its saved state, what it writes alone.
2. **One pass for several users. BUILT, one row a part** ([PERF-312](../benchmarks/performance-index.md); `{"together": ...}`): each layer computes each conversation's row on its state, the sums of the rows travel while the others are computed; the same tokens as alone (checked byte for byte). Locally 1.34 to 1.76 times the turns' tokens a second with 2 to 4 conversations and an emulated card. **Rows grouped in a part, built, off unless set** ([PERF-313](../benchmarks/performance-index.md)): 16 to 33 percent less computing a row locally with 4 to 16 users; one user is as before. **Measured on the ring** ([PERF-314](../benchmarks/performance-index.md)): a row a part is faster than grouped at 2, 4 and 8 users, so it stays the only way used.
3. **Reading in pieces beside the others' writing. BUILT** ([PERF-324](../benchmarks/performance-index.md); `{"turn": k, ...}` in `qwen-ring-node --converse`): turns of several connections served together; a joining text is read 32 rows at a time between the others' tokens, about half the time each; the same tokens. Locally the writers keep about half their speed and wait under half a second instead of the whole read, the text takes about twice as long; ring NOT measured.
4. The application chooses the mix by itself (drafts when one user writes; rows for the others when several do). **Open:** drafts while several write. Derived from the measured passes, not measured: a draft row costs a pass what another user's row costs, so drafts can help 2 and 4 users (the pass is not yet full) and hardly 8.

Ring measurements cost about USD 1 to 1.5 each and need the owner's go.
