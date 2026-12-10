# ADR 0096: several users at once: what is tested, in what order, and what is predicted

Date: 2026-11-03. Status: **decided for the three tests made: the curve of an expert on the nodes ([PERF-136](../benchmarks/expert-tokens-curve.md)), several users on sixteen nodes ([PERF-137](../benchmarks/several-users-sixteen.md)) and what makes the owners answer later ([PERF-139](../benchmarks/users-away-from-the-rows.md)). No mode of the owner's gate becomes the default; in the third test the coupling of a user and the attention rows on one node is a real cost at 2 to 8 users, the gate costs nothing, and no placement or layout becomes a default (one user loses about 4% in both); a design that relieves a peer with sessions of the rows is proposed.** The predictions and rules of all were written before they ran.
Builds on the local study [multi-user-local-study.md](../benchmarks/multi-user-local-study.md) and on [ADR 0095](0095-what-is-fast-and-exact-is-the-default.md).

## Why

The owner's aim is that each user keeps the tokens per second of one user as users are added. On four nodes each user kept 0.79, 0.66 and 0.57 of one user's speed with two, three and four users (PERF-108); on sixteen nodes nothing has been measured with more than one user. A queue model fitted to those points sees under 3% from reading an expert once for several users and sees fewer bytes per token as the lever,
but it is a guide: the owner's rule is that an idea is tested before it is dropped. This ADR lists the tests, cheapest first.

## The tests

1. **The curve of an expert called with 1, 2, 4, 8 and 12 tokens on one `4 vCPU / 32 GiB (AMD EPYC 9R14)`** (`split12-bench --expert-tokens`, authored weights of the real shape, a bank of 16 experts that does not fit the caches and a bank of one that does, 1, 2 and 4 threads, groups of 2, 3 and 4 tokens a decode). No model, one node, about half an hour of stack. It tells whether two tokens cost one call on the nodes' memory, which the laptop cannot say.
2. **Several users on the ring of sixteen** (one campaign): one, two, four and eight users on different nodes at once, with the defaults of ADR 0095, in three settings of the owners: the calls as now with the per-expert counters on (`MESH_LAB_EXPERT_COMBINE=count`), one pass at a time in arrival order (`serial`), and one pass at a time with the queued calls for the same expert grouped (`group`). The gate (`apps/mesh-peer/src/combine.rs`) is built and tested; every row is bit-identical to the expert run alone.
   The same campaign carries the cost of one more token in a pass (prompts of 1, 2, 4, 8 and 16 tokens with the profile on) and the per-expert counts of the real routing.
3. **What makes the owners answer later with more users** (one campaign, after the analysis of [PERF-138](../benchmarks/where-a-users-time-goes.md)): the users on other nodes than the ones that hold the attention rows, the attention rows asked from sixteen owners, the gate off, and the CPU an owner uses at one and at eight users. Section below.
4. **A Qwen model of about 30 billion parameters, in BF16 and in 3 to 3.5 bits** (a separate ADR when it is prepared): what the quantization loses and what it gains.

## Prediction and rule of the first test (written before it ran)

- **Prediction.** On the nodes' AMD cores, at 4 threads with the bank that does not fit the caches, the time of a call is about the larger of the memory time of an expert (0.33 ms, the 31 GB/s of PERF-111) and 0.15 ms a token, plus 0.03 ms: **0.36 ms for 1 token, 0.36 for 2, 0.63 for 4, 1.23 for 8 and 1.83 for 12** (0.36, 0.18, 0.16, 0.15 and 0.15 ms a token). With the bank of one expert (cached) a token costs 0.1 to 0.2 ms at 4 threads from the second token on. Groups of 3 and 4 tokens are within 8% of the group of 2 (80%).
  The chance I put on the second token costing at most a quarter of a call (the time of 2 tokens at most 1.25 times the time of 1, 4 threads, bank of 16): **55%**.
- **Rule.** It sets what to expect of the grouping arm, which runs either way: if the time of 2 tokens is at most 1.25 times that of one, reading an expert once for two users is expected to help in the second test; if it is at least 1.6 times, it is expected to do nothing; between the two it is open. If a group of 3 or 4 tokens is at least 10% faster than 2 at 4 threads on the nodes, the group of the engine is raised on the nodes (a new ADR, with the exactness test that already exists).

## Limits fixed in advance

One CPU family and one instance type; authored weights of the real shape, not real experts; the curve of a bench, not of the owner under load. A failed launch is reported with its cause and cost, and relaunched only if the cause was ours. The credit gate counts only what cloud has not shown yet (owner decision 2026-11-03).

## Prediction and rule of the second test (written before it runs)

**The run.** Sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, every expert on two owners, the defaults of ADR 0095 (nothing set but the gate). The owners run six blocks, restarted between them: `count`, `serial`, `group`, `group`, `serial`, `count` (so that a drift of the nodes shows). In each block 1, 2, 4 and 8 users generate at once on nodes 0 to U-1, started at the same instant, 8 generations of 32 tokens each, the prompt of user k being k mod 3: 24 rounds.
Every run's logits are compared with the hashes of the earlier campaigns. The prompts-of-n-tokens test and the per-expert counts: the counts come with the gate; the prompts of chosen lengths need the tokenizer and are left to a later campaign.

**Prediction** (tokens per second of each user as a share of one user's, `count` blocks; the level of the nodes of each launch differs by up to 9%, so only ratios are predicted):
- two users **0.80** (0.70 to 0.90), four users **0.52** (0.42 to 0.65), eight users **0.26** (0.15 to 0.40);
- `serial` over `count`: **1.00** (0.93 to 1.05) at each number of users; `group` over `serial`: **1.00** (0.98 to 1.04) at four and eight users;
- the share of passes of the `group` blocks with two calls or more: **6%** (3% to 12%), about 1.1 calls a pass;
- `count` with one user within 3% of the same configuration without the gate (PERF-135, same code path but a lock a call);
- every run exact: **96%**; the busiest tenth of the experts receives 15% to 25% of the calls.

**Rule.** A mode other than `count` becomes the owner's default (rule of ADR 0095) if every run is exact, its per-user speed is at least **1.03** times that of `count` on average over four and eight users, and no number of users (2, 4, 8) is below 0.99. The queue model is a good guide if the `count` ratios for two and four users are within 0.1 of the prediction.
If `serial` is more than 5% slower than `count` at two users or more, serializing the calls costs by itself, whatever the grouping does, and `group` stays a laboratory option.

**Limits.** One user per node at most; three prompts; the owners of the ring serve the users; one launch; the per-block counts of the gate are for all the rounds of a block, not for each number of users.

## Prediction and rule of the third test (written before it runs)

**What PERF-138 found, from the files PERF-137 collected.** At eight users 56% of the time a user loses is in the expert asks and 30% in the attention-row asks: the owners answer later, all of them, and the owners of nodes 0 to 7 (which hold the attention rows and, in the test, hosted the users) answer 47% later than the others (0.83 against 0.56 ms) and use 12.0 ms of CPU a token against 8.5. It does not say whether the difference comes from the rows, from the session peer on the same four cores, or from both.

**The run.** Sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, every expert on two owners, the defaults of ADR 0095, 1, 2, 4 and 8 users at once as before (8 generations of 32 tokens, prompt k mod 3, started at the same instant). Arms: **A** users on nodes 0 to U-1 (as PERF-137); **B** users on nodes 8 to 7+U (no node holds rows and hosts a user, up to U = 8); **C** as A with the query, key and value rows (and the prompt rows) on sixteen owners instead of eight (`qkv_owners` 16 on the owners and the users). Owner blocks, restarted between them: (1) no gate, 8 owners for the rows: A1 A2 A4 A8 B1 B2 B4 B8; (2) the gate in `count`: A1 A2 A4 A8; (3) no gate, 16 owners for the rows: C1 C2 C4 C8; (4) as (1) in the reverse order, so that a drift of the nodes shows; (5) no gate, only one user, four rounds; (6) no gate, only eight users, two rounds (these two for the CPU an owner uses a token at one and at eight users). 30 rounds.

**Prediction** (ratios inside one launch, since the level of the nodes of each launch differs by up to 14%):
- **B over A**: 1 user **1.00** (0.97 to 1.03), 2 users **1.01** (0.98 to 1.04), 4 users **1.03** (0.99 to 1.08), 8 users **1.05** (1.00 to 1.12). The reasoning: at four users a node that hosts a user and holds rows answers 0.12 ms later than a plain one and a node that only holds rows 0.05 ms later, so the user accounts for about 0.07; with B no node has both.
- **C over A**: 1 user **0.975** (0.94 to 1.01; PERF-124 found sixteen owners 2.6% slower with one user), 2 users **0.99** (0.95 to 1.03), 4 users **1.01** (0.96 to 1.06), 8 users **1.03** (0.97 to 1.09): the rows weigh on the eight owners at 67% busy against 42%, and sixteen owners spread that, at the price of more asks a layer.
- **The gate**: `count` over no gate within 2% at every number of users (**1.00**, 0.97 to 1.02).
- **The CPU an owner uses a token** at eight users within 15% of the CPU at one user (70%); if so, the owners are busy about 1.4 cores of 4 (plain) and 2.0 (rows) at eight users and the slowdown is queueing and sharing of cores, not a cost per ask that grows.
- **Which role costs what** (B at four users, expert asks, blocks 1 and 4): a node that hosts a user answers **0.07 ms** later than a plain node (0.03 to 0.12) and a node that only holds rows **0.05 ms** later (0.02 to 0.09).
- every run exact: **96%**.

**Rule.**
- *B*: if every run is exact and B over A is at least **1.03** on average over four and eight users with no number of users below 0.99, the sharing of cores between a session peer and the owner that holds rows is a real cost, and a next ADR designs how a peer with sessions is relieved of the rows (not a setting for now). If B over A is below 1.02 on that average, the roles are not the cause and the placement idea is closed; what remains is the load every owner has.
- *C*: sixteen owners for the rows become a choice for rings with many active sessions (not the default, which is set for one user) if every run is exact, C over A is at least **1.05** at eight users and at least 1.03 on average over four and eight, and one user loses less than 3% (at least 0.97).
- *Gate*: if `count` over no gate is below 0.98 at any number of users, the gate costs by itself and the comparisons of PERF-137 are restated with that cost.
- *CPU*: if the CPU a token at eight users is more than 25% above that at one user, the owners lose time to contention (spinning, cache, memory) and the next test is on that, before any placement.

**Limits.** One launch; three prompts; the users are the first eight nodes or the last eight; the CPU figures are whole blocks of one number of users; a failed launch is reported with its cause and cost.

## Result of the third test

[PERF-139](../benchmarks/users-away-from-the-rows.md), sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, 30 rounds, 110 user runs, **all with the logits of the earlier campaigns** (predicted at 96%). Tokens per second of each user, A / B / C: 50.1 / 48.2 / 47.9 with one user, 40.2 / 40.7 / 40.0 with two, 30.5 / 33.4 / 32.0 with four, **20.8 / 23.0 / 22.9 with eight**. **B over A 0.961, 1.013, 1.095, 1.107** (predicted 1.00, 1.01, 1.03, 1.05: right for two, a little higher for four and eight, below for one); **C over A 0.956, 0.995, 1.051, 1.099** (predicted 0.975, 0.99, 1.01, 1.03: in the ranges for one to four, just above at eight). `count` over no gate 0.999 to 1.005; the CPU an owner uses a token with eight users over one user **0.88**; in B at four users a node that hosts a user answers 0.059 ms later than a plain one and a node that only holds rows 0.044 (predicted 0.07 and 0.05).
By the letter of the rules neither B nor C is met: each fails only at one user (0.961 and 0.956, the floors were 0.99 and 0.97), while the average over four and eight users is 1.101 and 1.075. **The coupling of a user and the attention rows on one node is a real cost at 2 to 8 users (about 4.5 ms of the 48 a token at eight users), the gate costs nothing by itself, and a token costs an owner the same CPU at eight users as at one.** About 84% of the slowdown from one user to eight remains in B and in C: the load every owner has, not a cost that grows. The speed of one user comes first, so neither the placement of the users nor the sixteen owners for the rows becomes a default.
**Proposed, not decided:** a design in which a peer that has sessions holds fewer rows, or the rows are asked from sixteen owners only while several sessions are active (two layouts of the rows on the owners, a choice per session); its gain is at most the 10% seen at eight users and nothing at one user. Other levers for the load every owner has, each to be tested before it is dropped or adopted: fewer bytes an ask (low-bit weights), the rows' asks of several users answered in one pass (the same matrix at the same layer), a choice of the owner of an expert's two copies by load (the busiest owner receives 1.19 to 1.29 times the mean), more owners.

## Result of the second test

[PERF-137](../benchmarks/several-users-sixteen.md), sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, 24 rounds, 90 runs, **all with the logits of the earlier campaigns**. Each user keeps **0.81, 0.62 and 0.42** of one user's speed with two, four and eight users (predicted 0.80, 0.52 and 0.26: right for two, in the range but 0.10 high for four, above the range for eight); together they make 80, 123 and 166 tokens per second.
`serial` over `count` 0.997, 1.006, 1.027, 1.010; `group` over `serial` 0.956, 1.011, 0.997, 1.008. **In the `group` blocks 0.34% to 0.39% of the passes took two calls or more** (predicted 6%): calls for the same expert hardly ever meet in a queue. By the rule (mean over `count` at 4 and 8 users at least 1.03) `serial` 1.019 and `group` 1.021: **no mode becomes the default.**
`group` over `serial` is 1.00, so the small gain of `serial` (2.7% at four users, in all eight paired rounds) is from running one pass at a time, not from grouping; `group` is 4.7% slower with one user. The queue model is a good guide by its own test, and too pessimistic at eight users. The owners' queue is not what costs a user its speed (`serial` equals `count`); where the speed goes is analysed in [PERF-138](../benchmarks/where-a-users-time-goes.md) (the owners answer later; the ones that hold rows and host a user answer latest); the causes still open are the owner and the session peer sharing four cores on a user's node (PERF-109 measured 1% to 3% on another mesh), the owners' memory bandwidth and the network.
One launch was interrupted by the expiry of the login's token and resumed on the same stack; no run without the gate was made, so its own cost is not isolated.

## Result of the first test

[PERF-136](../benchmarks/expert-tokens-curve.md), three `4 vCPU / 32 GiB (AMD EPYC 9R14)` at once (AMD EPYC 9R14, AVX-512 present), 10.6 minutes, at most USD0.17 (a first launch stopped before the cloud: one node in the plan, the pilot allows 3, 4, 8 or 16). With 4 threads and the experts read from memory a call takes **0.28, 0.35, 0.52, 0.93 and 1.40 ms for 1, 2, 4, 8 and 12 tokens** (predicted 0.36, 0.36, 0.63, 1.23, 1.83: the nodes are 20% faster than I assumed). **The second token costs 26% of a call**
(the line I wrote was 25%: by my rule "open", in effect the favourable case), and two or four coinciding calls cost 37% or 54% less than separate ones. **Groups of 3 and 4 tokens a decode are 5% to 20% slower than 2** from four tokens on (I had put 80% on "within 8%"): the engine's group stays at 2. The memory is the floor for one token (0.28 ms, 33 GB/s) and the compute is a quarter of what the cores can do;
the nodes have AVX-512, which the kernel does not use. The queue model with this curve still sees nothing from grouping up to eight users, and the grouping arm of the second test runs either way.
