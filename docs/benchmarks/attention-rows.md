# Does asking the owners for the query, key and value rows make one user faster?

2026-11-01, twenty-second campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-112](performance-index.md). [PERF-107](token-breakdown.md) put the time of a token of one user on four `4 vCPU / 32 GiB (AMD EPYC 9R14)` at
44.4ms and showed that the 14.2ms of attention projections are read by the session peer alone, at the bandwidth of one node, while the
other three nodes wait. [ADR 0075](../adr/0075-query-key-value-rows-on-the-owners.md) (stage 2 of
[ADR 0066](../adr/0066-row-sharded-dense-projections.md)) has the session peer ask each of the four owners for its quarter of the rows
of the query, key and value matrices of every layer instead. This campaign measures it against the old way on the same nodes.
Machine-readable summary: [attention-rows-results.json](attention-rows-results.json); raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (four cores, DDR5), original BF16 OLMoE in one shard of 256 experts per node, persistent TLS, split layout,
kit revision `82778c7`; the mesh of PERF-108 to PERF-111 (an owner and at most one session peer on every node, eight connection threads
per owner). Each owner also holds rows `512k..512k+512` of the query, key and value matrices of the 16 layers (100MB), which it derives
at start from the attention files it already has; the job checks that all 16 are loaded. A decode step of a session peer then sends one
`ProjectRows` request per owner and layer (the operation of the vocabulary head, no change to the protocol) and joins the four
answers; the prompt, the output projection and everything else stay as they were. Three settings ran one after the other on the same
nodes, the order rotating with the repetition:

- `owners`: the rows asked from the four owners, with three long-lived threads for the fan-out (the default);
- `spawn`: the same, with threads started for every call (a laboratory control, to measure what starting threads costs);
- `local`: the three matrices read by the session peer, as before (a laboratory control).

One user was run five times (on nodes 0, 1, 2, 3 and 0 again); two and four users once each. Each run is 8 generations of 32 tokens.
21 rounds, 33 user runs, every node watched during each round as in PERF-109.

## Result 1: the output does not change

All 33 user runs have the 32 logit hashes of the same prompt in the single-stream campaigns, in all three settings, and the three
settings give the same hashes for the same prompt. No owner reported a failed session.

## Result 2: one user is 9.3% faster

Median over five repetitions (range in brackets):

| Setting | Tokens per second | Milliseconds per token | Expert dispatch | Head | Asking for the rows |
|---|---:|---:|---:|---:|---:|
| `local` (before) | 21.86 (21.03-22.31) | 45.7 (44.8-47.6) | 23.2ms | 2.5ms | - |
| `spawn` | 23.27 (22.09-23.52) | 43.0 (42.5-45.3) | 23.3ms | 2.5ms | 7.66ms |
| `owners` (default) | **23.93** (23.07-24.37) | **41.8** (41.0-43.3) | 23.2ms | 2.6ms | 6.22ms |

Paired by repetition (the three runs of a repetition are on the same nodes one after the other): `owners` over `local` is 1.093
(1.090-1.098, every one of the five pairs), `spawn` over `local` 1.054 (1.051-1.068), `owners` over `spawn` 1.036 (1.028-1.044). The
dispatch and the head take the same time in all three, so the 3.9ms that the owners save per token is the difference between reading
the three matrices alone and asking for them: the local time, derived as the asked time plus what was saved, is 10.1ms per token,
close to the 10.6ms of PERF-107. The session peer keeps 0.81 CPUs busy instead of 1.05, each owner on a node with a user 0.95
instead of 0.70. The `local` setting here, 21.86 tokens per second, is what PERF-108 (21.96) and PERF-111 (21.68) measured on other
launches of the same nodes.

## Result 3: where the rest of the time goes

A layer's ask takes 0.401ms as the session peer sees it (0.398-0.405 over the five repetitions); reading the three matrices alone
took about 0.63ms. The owners read 6MB each, about 0.17ms at the 33-37GB/s of a node, and the average time of a request on a lane is
0.31ms, so the round trip and the hand-off cost about 0.14ms and the join of the four answers (the slowest owner, the hand-off to the
calling thread) 0.09ms more. Starting threads for every call (`spawn`) makes a layer's ask 0.494ms: **0.093ms per layer, 1.4ms per
token, 3.6% of the speed**, which the long-lived threads remove. The model of the ADR put the gain at 5-6ms; it is 3.9ms, 49% of the
8ms that a round trip of no cost would give, because each of the 16 round trips costs 0.23ms more than the owner's read.

Two consequences. The output projection stays local: an ask costs 0.40ms, and reading that matrix alone takes 0.22ms. And the expert
dispatch, which starts three threads per layer as the `spawn` setting does, pays the same 0.09ms per layer, about 1.4ms per token that
long-lived threads there should recover (not measured).

## Result 4: with several users there is no gain (indicative)

One repetition each, so inside the spread of the runs:

| Users | `local` | `spawn` | `owners` | `owners` over `local` | Ask per layer, `owners` |
|---:|---:|---:|---:|---:|---:|
| 2 | 17.70 | 17.98 | 18.41 | 1.040 | 0.550ms |
| 4 | 12.85 | 12.50 | 12.66 | 0.984 | 0.845ms |

(tokens per second of each user). With four users the owners are busy serving experts and each ask takes 0.85ms instead of 0.40ms, which
cancels what the rows split saves. The mesh reads the same bytes per token as before, only spread over the nodes, so under sharing the
limit is the same capacity as in PERF-111.

## What this means

- **For one user, the rows asked from the owners are adopted as the default of the session peer of the mesh** (`resident-user`):
  +9.3% in five of five pairs with identical logits. The lab control `MESH_LAB_LOCAL_QKV=1` keeps the old way for attribution. The
  other examples are unchanged.
- **It is a step, not the jump** the owner asked for: 21.9 to 23.9 tokens per second. What is left in a token of 41.8ms: expert
  dispatch 23.2ms (55%), the asks 6.2ms, head 2.6ms, and about 9.8ms of everything else (the output projection, 3.5ms of it, the
  norms, the router and the prompt, which these per-token figures include as in the earlier reports).
- **Next levers for one user,** in the order the data supports: long-lived threads for the expert dispatch (about 1.4ms, measured
  here as the cost of starting threads); the experts of a layer spread evenly over the owners, since the slowest owner decides and
  holds about 3.3 of the 8 chosen experts on average (modelled about 5ms if each expert lives on two owners, which doubles the
  expert RAM per node; not measured); fewer round trips.

## Limits

One campaign, four nodes of one AMD type in one region on Linux; three prompts, one per node, of 32 tokens. Five repetitions for one
user, one for two and four users. The derived local time of the rows (10.1ms) and the split of an ask into read, round trip and join
use the node's streaming rate and are not measured. The prompt still uses the local matrices, so the session peer still holds the
three matrices (this stage gains speed, not memory). The owners are a laboratory loop (the product node still serves one connection at
a time). No Windows end-to-end run. The campaign ran 37.0 minutes from launch to verified cleanup (compute upper bound about USD0.75);
the free-credits ceiling was checked before launch (USD126.12 remaining, spend not yet posted estimated at USD35.01, campaign at most
USD5.01); billing is not final and this is not an invoice. Cleanup verified: no instance, no volume, no stack, temporary role deleted.
