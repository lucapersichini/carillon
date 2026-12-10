# With eight users on the ring of sixteen, users on nodes that hold no attention rows each make 10.7% more tokens per second, and the rows on sixteen owners give 9.9%; a single user loses about 4% in both

2026-11-03, forty-sixth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-139](performance-index.md). The third test of [ADR 0096](../adr/0096-several-users-at-once-what-is-tested.md), after the analysis of [PERF-138](where-a-users-time-goes.md): what makes the owners answer later when several users generate at once. Machine-readable summary: [users-away-from-the-rows-results.json](users-away-from-the-rows-results.json); the raw files stay in ignored local storage.

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, every expert on two owners, the glibc set, the binaries of the committed tree (`fc5d954`; the commits since are documents only), the defaults of [ADR 0095](../adr/0095-what-is-fast-and-exact-is-the-default.md) unless a field is named. Three arms of users (1, 2, 4 and 8 at once, started at the same instant, 8 generations of 32 tokens each, the prompt of user j being j mod 3):

- **A**: users on nodes 0 to U-1, as in PERF-137. The first eight owners hold the attention rows, so the user nodes hold rows too.
- **B**: users on nodes 8 to 7+U. No node holds rows and hosts a user.
- **C**: as A, with the query, key and value rows (and the prompt rows) on sixteen owners instead of eight (`qkv_owners` 16 on the owners and the users).

Six owner blocks, restarted between them: (1) no gate, A1 A2 A4 A8 B1 B2 B4 B8; (2) the gate in `count`, A at 1, 2, 4 and 8; (3) no gate, rows on sixteen owners, C at 1, 2, 4 and 8; (4) as (1) in the reverse order, so that a drift of the nodes shows; (5) no gate, one user, four rounds; (6) no gate, eight users, two rounds (the last two for the CPU an owner uses a token at one and at eight users). 30 rounds, 110 user runs. Nothing failed and nothing was resumed.

## Result: every run has the logits of the earlier campaigns

Tokens per second of each user (the mean of the users of a round, then of the two sweeps for A and B); in brackets, the share of the same arm's one user:

| Users | A | B | C | A with the gate (`count`) |
|---:|---:|---:|---:|---:|
| 1 | 50.12 | 48.15 | 47.91 | 50.19 |
| 2 | 40.21 (0.80) | 40.74 (0.85) | 39.99 (0.84) | 40.18 (0.80) |
| 4 | 30.49 (0.61) | 33.40 (0.69) | 32.03 (0.67) | 30.63 (0.61) |
| 8 | 20.81 (**0.42**) | 23.03 (**0.48**) | 22.86 (**0.48**) | 20.86 (0.42) |

Together the eight users make 166.5 tokens per second in A, **184.2 in B** and 182.9 in C.

| Ratio | 1 user | 2 users | 4 users | 8 users |
|---|---:|---:|---:|---:|
| **B over A** | 0.961 | 1.013 | **1.095** | **1.107** |
| **C over A** | 0.956 | 0.995 | 1.051 | **1.099** |
| `count` over no gate | 1.001 | 0.999 | 1.005 | 1.002 |

The two sweeps agree: B over A is 1.094 and 1.096 at four users, 1.112 and 1.101 at eight; in the first sweep every one of the 8 users of B at eight users (22.6 to 23.6 tokens per second) is faster than every one of A (20.4 to 21.3). A drifted by 0.2% to 0.7% and B by 0.3% to 0.6% between the two sweeps. A alone in a block of its own (one user 50.15, eight users 20.77) is where it was in the mixed blocks.

### Where the time goes, milliseconds a token

| | Window | Attention rows | Expert asks | Head | Prompt rows | Rest |
|---|---:|---:|---:|---:|---:|---:|
| A, 1 user | 19.95 | 4.04 | 9.19 | 0.89 | 0.31 | 5.51 |
| B, 1 user | 20.77 | 4.29 | 9.43 | 1.20 | 0.29 | 5.55 |
| C, 1 user | 20.87 | 4.77 | 9.23 | 0.89 | 0.44 | 5.55 |
| A, 8 users | 48.07 | 12.38 | 24.57 | 1.80 | 0.69 | 8.63 |
| B, 8 users | 43.43 | 10.47 | 23.47 | 1.59 | 0.61 | 7.29 |
| C, 8 users | 43.77 | 8.83 | 24.22 | 1.74 | 0.67 | 8.31 |

At eight users B takes 4.64 ms a token off A: 1.91 from the attention rows, 1.10 from the expert asks, 1.34 from the rest and 0.29 from the head and the prompt rows. C takes 4.30 off, 3.55 of it from the attention rows. With one user B adds 0.82 ms (0.25 to the rows, 0.24 to the expert asks, 0.31 to the head) and C adds 0.92 (0.73 to the rows, 0.13 to the prompt rows).

### How long an owner takes to answer, as the user saw it (milliseconds an ask)

| Expert ask | Node hosts a user and holds rows | Node hosts a user | Node holds rows | Plain node |
|---|---:|---:|---:|---:|
| A, 4 users | 0.605 | | 0.523 | 0.476 |
| B, 4 users | | 0.529 | 0.514 | 0.470 |
| A, 8 users | **0.823** | | | 0.556 |
| B, 8 users | | 0.667 | **0.739** | |
| C, 8 users | 0.786 | | 0.617 | |

A at eight users repeats PERF-138 (0.83 against 0.56). In B at four users a node that hosts a user answers 0.059 ms later than a plain one and a node that only holds rows 0.044 ms later; at eight users no node is plain, and the nodes that hold rows (0.739) answer later than the nodes that host a user (0.667).

### The CPU an owner uses a token

In the blocks of one number of users: **nodes 0 to 7 used 13.7 ms of CPU a token with one user and 11.7 with eight, nodes 8 to 15 8.8 and 8.2: eight users over one user is 0.88.** A fit over the six blocks gives an idle cost of 0.006 cores for the plain owners and 0.018 for the others, so the idle time between rounds does not carry it.

## Against the prediction written first (ADR 0096)

| What | Predicted | Measured |
|---|---|---|
| Every run exact | 96% | **yes, 110 of 110** |
| B over A, 1 / 2 / 4 / 8 users | 1.00 (0.97 to 1.03) / 1.01 (0.98 to 1.04) / 1.03 (0.99 to 1.08) / 1.05 (1.00 to 1.12) | **0.961** (below) / 1.013 / **1.095** (just above) / 1.107 |
| C over A, 1 / 2 / 4 / 8 users | 0.975 (0.94 to 1.01) / 0.99 (0.95 to 1.03) / 1.01 (0.96 to 1.06) / 1.03 (0.97 to 1.09) | 0.956 / 0.995 / 1.051 / **1.099** (just above) |
| `count` over no gate | 1.00 (0.97 to 1.02) | 0.999 to 1.005 |
| CPU a token at 8 users over 1 user | within 15% | 0.88 (12% less) |
| A node that hosts a user, over a plain one (B, 4 users) | 0.07 ms (0.03 to 0.12) | 0.059 |
| A node that only holds rows, over a plain one (B, 4 users) | 0.05 ms (0.02 to 0.09) | 0.044 |

The rules written beforehand:

- **B** (every run exact, B over A at least 1.03 on average over four and eight users, no number of users below 0.99): the average is **1.101**, but one user is 0.961, so **by the letter the rule is not met.** What the rule was after, whether the user and the rows on one node are a real cost, is answered for 2 to 8 users (1.013, 1.095, 1.107) and not for one. It is not a setting: it asks for a design (below).
- **C** (exact, at least 1.05 at eight users, at least 1.03 on average over four and eight, one user at least 0.97): 1.099, 1.075 on average, but one user is 0.956, so **by the letter the rule is not met**: the sixteen owners do not become a choice by this rule.
- **The gate** costs nothing by itself (0.999 to 1.005, the rule's floor is 0.98): the comparisons of PERF-137 stand, and the 4.7% that `group` lost with one user there is the grouping, not the gate.
- **CPU**: 0.88, far from the 1.25 that would say the owners lose time to contention. A token costs an owner the same CPU with eight users as with one.

## What it means

- **The cause is partly found.** Where the rows and the users land on the same nodes, those nodes answer the latest and the step of every user waits for them. Moving the users off the rows, or the rows onto all sixteen owners, takes about 4.5 ms a token off 48, and each user makes about 10% more at eight users; both moves help a little at four and not at two.
- **Most of the slowdown is elsewhere.** In B eight users still keep 0.48 of one user's speed (23.0 against 48.2), and in C 0.48. The window grows from 20 to 43 ms a token in B and in C against 48 in A: about 84% of the 28.1 ms that A adds from one user to eight remains, the load every owner has, also the plain ones (0.37 to 0.56 ms an ask in A). The work of a token does not grow (the CPU is the same), the nodes are not saturated (1.4 cores of 4 for a plain owner at eight users), and the asks of the users arrive together, as the users started together: this fits waiting in line at owners that work as fast as ever, not a cost that grows. It is not proved, and the users here start at the same instant, which makes their asks arrive together more than real users would.
- **One user pays for both moves**: the user on a node that holds no rows loses 3.9% (consistent with the rows, the head and some expert asks being over the network and no longer on the node, 0.8 ms a token), and the rows on sixteen owners lose 4.4% (twice the asks for the rows, 0.7 ms a token). The speed of one user comes first, so neither becomes the default.
- **Both together point to a design, not a setting**: a peer that has sessions holds fewer rows, or the rows are asked from sixteen owners only while several sessions are active. That needs two layouts of the rows on the owners and a choice per session; its gain is at most the 10% seen here at eight users, nothing at one user. Proposed in the ADR, not decided.

## Limits

One launch; three prompts; the users all start at the same instant (real users would not, which spreads the asks); B at eight users uses nodes 8 to 15 and A nodes 0 to 7, so the node numbers differ as well as the roles (the 16 nodes are one family and one draw); C has one sweep; C also puts the prompt rows on sixteen owners (a share of 1%); the CPU is for whole blocks of one number of users; the gate was measured at A only. One launch, 47.2 minutes from the request of the stack to verified cleanup (48.5 from the temporary role): compute, disks and endpoints at most USD4.12, billing not final, not an invoice. The credit gate counted only what cloud had not shown yet (USD93.97 shown, 42.88 not yet taken off, 51.09 against 32.34 needed for an envelope of USD16.17). Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume or stack, temporary role absent).
