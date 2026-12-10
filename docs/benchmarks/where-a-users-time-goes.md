# With eight users on the ring of sixteen, 56% of the time a user loses is spent waiting for experts and 30% for the attention rows: the owners answer later, and the ones that also host a user answer latest

2026-11-03, an analysis of the files [PERF-137](several-users-sixteen.md) already collected (no new campaign, USD0), indexed as [PERF-138](performance-index.md). The question left open there: where does the speed of a user go when others use the ring? Machine-readable tables: [where-a-users-time-goes-results.json](where-a-users-time-goes-results.json).

## What was read

The session peer of every user reports, for its 256 tokens, how long it waited for the attention rows (`qkv`), for the expert asks (`dispatch`), for the head and for the prompt rows, and, for each owner, the time its asks to that owner took (`invocation_ms` over `calls`, and `qkv_ms` over `qkv_calls`). The rest of the window (`rest`) is what no ask accounts for: the session peer's own work and any waiting on its own node. Only the `count` blocks are used (`serial` and `group` move these figures by 3% at most): 2, 4, 8 and 16 user runs for 1, 2, 4 and 8 users.

## Result: where the time goes, in milliseconds a token

| Users | Window | Attention rows | Expert asks | Head | Prompt rows | Rest |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.2 | 4.0 | 9.2 | 0.9 | 0.3 | 5.7 |
| 2 | 25.0 | 5.2 | 12.0 | 1.2 | 0.4 | 6.2 |
| 4 | 32.6 | 7.3 | 16.3 | 1.4 | 0.5 | 7.1 |
| 8 | 48.1 | 12.3 | 24.7 | 1.8 | 0.7 | 8.6 |

Of the 27.9 ms a token gains from one user to eight, **55.5% is in the expert asks, 29.6% in the attention rows, 10.3% in the rest, 3.2% in the head and 1.3% in the prompt rows.** The session peer's own work is not where the speed goes; it is the asks, which wait longer because the owners answer later.

### How long an owner takes to answer, as the user saw it (milliseconds an ask)

| Users | Expert ask, node hosts a user | Expert ask, attention rows only | Expert ask, plain | Attention-row ask, hosts a user | Attention-row ask, rows only |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.34 | 0.37 | 0.37 | 0.15 | 0.18 |
| 2 | 0.46 | 0.43 | 0.42 | 0.21 | 0.20 |
| 4 | **0.60** | 0.53 | 0.48 | 0.27 | 0.24 |
| 8 | **0.83** | (none: the eight hold rows and a user) | **0.56** | 0.38 | (none) |

"Hosts a user" is the nodes 0 to U-1 where the users ran; "attention rows only" the nodes U to 7 (the first eight owners hold the rows); "plain" the nodes 8 to 15. With one user the node of the user answers fastest because the ask stays on the node.

- **Every owner answers later as users are added**, also the plain ones: 0.37, 0.42, 0.48 and 0.56 ms for 1, 2, 4 and 8 users.
- **On top of that, an owner that also serves the attention rows and hosts a user answers 0.26 ms later than a plain one at eight users** (0.83 against 0.56, 47% more). At four users, where the roles can be told apart, a node that only serves attention rows is 0.05 ms later than a plain one and a node that also hosts a user 0.12 ms later: the user on the node costs more than the rows.
- **The calls are not even**: the busiest owner receives 1.19 to 1.29 times the mean number of expert calls (owners 6, 7 and 8 most, owners 3 and 9 least), the same at every number of users.

### How busy the nodes were

The report of an owner has the CPU time of its process for a whole block (the cgroup's counter); the six blocks held the same 3,840 tokens each and agree to within 0.6 ms a token. **The owners of nodes 0 to 7 used 12.0 ms of CPU a token (11.0 to 13.8), the owners of nodes 8 to 15 used 8.5 ms (7.2 to 9.4)**: the difference, 3.5 ms, is the attention rows. At eight users, 166 tokens a second, that is about **2.0 cores of the 4 for an owner holding rows and 1.4 for a plain one**, and the session peer of a user used 0.59 cores more (`average_cpus`): **about 2.6 cores of 4 on the nodes that host a user and hold rows, 1.4 on the plain ones.** (This assumes a token costs the same CPU at eight users as in the mixture of the blocks; the next campaign measures it in blocks of one number of users.)
As a check from the other side: with the memory-bound service of PERF-136 (0.28 ms for an expert at four threads, 0.09 ms for the 3.1 MB of a layer's rows at 33 GB/s) the asks at eight users keep a plain owner about 42% busy and one that holds rows about 67%, of the same order.
The model of the queue (`mesh-queue-sim.py`) predicted 0.26 of one user's speed for eight users and the nodes gave 0.42. Its growth of the local work, 0.144 ms a layer for each extra user (PERF-108, four nodes), is 5.6 times what the ring of sixteen shows (the rest grows 0.026 ms a layer for each extra user): a likely reason for its pessimism at eight users, not tested.

## What it means

- **The cause is the owners answering later, and it comes from two places**: every owner has more asks to serve with more users (all four columns grow), and the owners that also hold attention rows and host a user are the slowest. The step of a token waits for the slowest owner of each layer, so the slowest role sets the pace.
- **Not yet separated**: whether the extra delay of the nodes that host a user comes from the session peer sharing four cores with its owner, from the attention rows being asked from eight owners only, or from both. PERF-109 measured 1% to 3% for separate cores on another mesh. The data above has no node that holds rows without hosting a user when eight users run.
- **Not measured**: whether an owner is limited by its memory or by its cores (the CPU time is for a whole block, so it cannot be split by the number of users), and the cost of the gate (no block ran without it).
- **What would help, if this is right**: fewer asks that wait for the same owners (attention rows spread over more owners, sessions away from the owners that hold rows), fewer bytes an ask (low-bit weights), more owners. These are tests, not decisions; the next campaign of [ADR 0096](../adr/0096-several-users-at-once-what-is-tested.md) writes its prediction first.

## Limits

One launch (the nodes of PERF-137), one session peer a node at most, three prompts, the first eight nodes as users. The role columns pool 2, 4, 8 and 16 user runs; the means have no spread given because a user run is one measurement. The CPU figures are for whole blocks, the service-time figures are those of PERF-136 on idle nodes, not times measured under load.
