# The attention of Qwen3-30B-A3B costs a decode step 40 to 80 ms more at a context of 512 tokens and about 1 s more at 4,000, on this machine; every speed of the project so far is at a context under 40 tokens

2026-11-07, local, not a cloud measurement. Asked by the owner ("does the context have to be computed every time, and it gets heavier at every step"); measured before anything is changed. `crates/mesh-engine/examples/context-bench.rs` (development only), run three times on a laptop (Intel Core i7-1355U, 10 threads, no other load that I started).

## What was measured

One layer of the attention with the **real geometry of Qwen3-30B-A3B** (hidden size 2048, 32 query heads and 4 key/value heads of 128, RoPE theta 1e6, query and key norms over each head) and synthetic weights. The cache is filled in chunks of 64 tokens (the prompt step), then 32 single tokens are appended (decode steps), and the `attend` phase of the engine's own profile (the scores against the cache, the softmax, the sum over the values) is read apart from the projections, which do not depend on the context. The figures for 48 layers are the one layer's times times 48. The cloud nodes were not used.

## What the code allows (read, not measured)

- the session peer's binary takes a **prompt of 1 to 64 tokens and 1 to 32 generated tokens a generation** (`resident-user.rs`): the longest context it can run is 96 tokens, and a scored text is chunks of 64;
- the engine's cache is **F32 (192 KiB a token for the 48 layers)** and refuses a capacity above **4,096 positions** (`cache capacity exceeds context or 4096`), with no sliding window: 4,000 tokens are 793 MB on the session peer;
- the scores and the sum run on **one thread, one query head after another** (`attend_exact`), the 8 query heads of a group each re-reading the same key/value head, with an f64 exponential per position.

## Result (laptop; one decode step, the attention of 48 layers)

| Context (tokens) | Cache, 48 layers | Attention a decode step | Cache chunk of 64 at that depth (a layer) |
|---:|---:|---:|---:|
| 21 to 32 | 10 to 13 MB | 4.8 to 5.9 ms | 0.8 to 1.7 ms |
| 512 | 107 MB | **40 to 82 ms** | 47 to 96 ms |
| 1,024 | 208 MB | **98 to 200 ms** | 128 to 222 ms |
| 2,048 | 409 MB | **222 to 367 ms** | 289 to 466 ms |
| 3,072 | 610 MB | 636 to 1,140 ms | 811 to 1,592 ms |
| 4,000 | 793 MB | **about 1,000 ms** | 652 to 712 ms |

The three runs differ by up to a factor of 2 (a laptop with hybrid cores); the order of magnitude and the growth do not: **linear up to 2,048 tokens, worse after (a layer's cache stops fitting the caches)**. The cloud's `attend` phase at the 5 to 37 tokens of its runs is 2.7 ms against 4.8 to 5.9 here, so the nodes are about half to three quarters of these times (not measured at longer contexts).

## What it means

- **Every speed of the project is at a context of 5 to 37 tokens**, where the attention is 4.6% of a decode step (2.7 of 58.7 ms). It is not the bottleneck there and nothing measured so far says anything about a longer one.
- **At 512 tokens the attention alone is 0.3 to 1 times today's whole decode step, at 1,000 tokens 0.8 to 2.6 times, at 2,000 tokens 1.9 to 4.7 times, at 4,000 tokens 8 to 13 times** (the laptop's times times 0.5 to 0.75 for the nodes, against the 58.7 ms of step 6's copy).
- **The prompt is worse**: a prompt of 1,000 tokens in chunks of 64 costs about a minute of attention here (16 chunks of 2 to 5 s), 4,000 tokens about a quarter of an hour (extrapolated from the points above, not run). The binary today refuses more than 64 tokens.
- The cause is the implementation, not the model: one thread over 32 independent heads, no sharing of a key/value head between the 8 query heads that use it, scalar accumulation, F32 cache. Heads are independent, so threads over heads and vectorised sums do not change an order of operations inside any one head: **the result can stay bit for bit the same**.

## Limits

One laptop, one layer scaled by 48, synthetic weights (the time does not depend on their values), three runs with large variation, no cloud measurement of long contexts, no measurement of the whole system at a long context (the binary refuses it). The cache refuses more than 4,096 positions, so 8,000 and 32,000 are extrapolation only.

**Update 2026-11-08, the bounds of the binary (PERF-163)**: with the attention by heads over the owners the pilot binary now accepts a prompt of up to 4,095 tokens and up to 256 generated tokens (the bounds above, 64 and 32, hold without it), the session peer keeps no K/V for such a run, and an owner's session grows from 256 positions up to `MESH_LAB_ATTENTION_CAPACITY` (48 KiB a position on one owner). Nothing was run on the real model: see ADR 0100, "Long prompts, more tokens and several sessions".

**Update 2026-11-08, the heads of a group together (PERF-161, local)**: the cause named above ("one thread over 32 independent heads, no sharing of a key/value head between the 8 query heads that use it") was half removed without changing a bit of the result. `attend_exact` now takes the query heads of a key/value head together (`crates/mesh-engine/src/attend_group.rs`): for one position the eight heads advance in the same loop over the 128 elements, each keeping `s = s + q * k` in the order of the elements as `dot_reference` does (a multiplication and then an addition, nothing fused), so a key row is read once for eight heads and the scores of eight heads are the lanes of one vector; the exponentials and their sum are the old ones; the value row is added to the eight outputs in the order of the positions. AVX2 (no FMA) is used when the CPU has it. The context equals `attend_reference` bit for bit (`prefill_tests`: 19 shapes, five of them again with the plain, non-AVX2 bodies, and a score that overflows refused). Same laptop, the engine's own `attend` phase through `context-bench`, the old and the new binary alternating, two rounds each:

| Context | Decode step, 48 layers, before (ms) | after (ms) | Gain | Chunk of 64 at that depth, one layer, before (ms) | after (ms) | Gain |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 51.5, 61.3 | 23.5, 26.1 | 2.2 to 2.3 | 62.5, 61.5 | 20.4, 28.6 | 2.1 to 3.1 |
| 2,048 | 230, 439 | 98, 118 | 2.3 to 3.7 | 393, 421 | 113, 114 | 3.5 to 3.7 |
| 4,000 | 799, 967 | 210, 246 | 3.8 to 3.9 | 497, 537 | 135, 180 | 3.0 to 3.7 |

The same with one owner's share of the heads (2 query heads on 1 key/value head, `MESH_HEADS=2 MESH_KV_HEADS=1`; one decode step of 48 layers): 512 tokens 3.0 to 3.1 ms before, 2.2 to 2.3 after; 2,048 tokens 14.4 to 16.9 before, 9.0 to 11.2 after; 4,000 tokens 30.8 to 45.8 before, 18.7 to 21.3 after (1.3, 1.5 to 1.9, 1.6 to 2.2 times): two lanes fill a vector badly. At 2,048 tokens an owner's attention is still about 9 to 11 ms a token. Where the time goes after the change (one layer, 32 heads, 2,048 tokens, microbench `attend-group-bench`, AVX2): the scores 0.29 ms, the exponentials 0.28 (the f64 `exp` of every head and position, kept because another function would change bits), the weighted values 0.42, 1.0 ms in all against 3.3 before. The scores are at the floor of the arithmetic without fusing (a multiplication and an addition for each of the 128 elements; 8 positions at once did not move them), a layout with the keys of eight positions side by side gave 2.4 times on two heads but not more than the row-major one on eight, and four threads over the four groups gave 4.2 times at 2,048 on this hybrid laptop but only 1.2 times over the single-thread AVX2 loop with threads started on every call (not conclusive). Not 10 times: the rule of the study (lift the caps at 10 times) is not met, so the caps (4,096 positions on the session peer, 512 on the owners, 64 prompt tokens in the binary, F32 cache of 192 KiB a token) stay as they are. Not measured: any cloud CPU, the whole system at a long context, a hit of the cache across several sessions.

**Update 2026-11-07, on three nodes** ([qwen3-dense-bench.md](qwen3-dense-bench.md)): the attention of 48 layers costs a decode step **4.3 ms at 21 tokens, 58 ms at 512, 116 at 1,024, 234 at 2,048, 362 at 3,072 and 492 at 4,000** (three nodes within 5 per cent, except one node 27 and 47 per cent slower at 1,024 and 2,048), and a chunk of 64 prompt tokens at depth 1,024 costs 6.6 s: the laptop's growth at about half its size at long contexts (not three quarters) and the same at 512. The estimates above hold.
