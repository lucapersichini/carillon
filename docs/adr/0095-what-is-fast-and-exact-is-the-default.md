# ADR 0095: what is fast and exact is the default, so that nobody has to know the options

Date: 2026-11-03. Status: **decided (owner's rule, 2026-11-03), implemented and verified together ([PERF-135](../benchmarks/defaults-together.md)): the defaults are exact and 3.0% faster than the explicit values on sixteen nodes.** The prediction and the rule of the run below were written before it.
Builds on [ADR 0094](0094-the-glibc-build-on-the-ring-of-sixteen.md) (the glibc build is the default), [ADR 0085](0085-query-key-value-rows-from-fewer-owners.md) and [ADR 0089](0089-prompt-rows-from-the-owners.md).

## The rule

The owner's rule: **whatever is faster and stable is the default.** The product is given as it is; a person must not lose time on optimizations they do not understand. The switches stay, as explicit values, so that a campaign can still compare one setting against another, but they are not what makes the product fast.
The rule is applied with the evidence of each ring: where an option was measured exact and faster it is the default; where it was not measured, or it costs something other than speed that a person has not agreed to, the old behavior stays and the report says why.
"Stable" is: the same bits as the earlier campaigns, in every run that was made with it.

## What is default now, and what is not

| Option | Evidence | Default |
|---|---|---|
| Binaries built for glibc | PERF-132, PERF-134: 1.116 and 1.125 over musl, nine runs of nine exact | **yes** (the `libc` field of the job, ADR 0094) |
| The 12-bit split layout, BF16 dense weights, pipelined requests, long-lived threads, side-by-side exact paths | ADR 0063 to 0069, 0076, 0088 | already |
| Query, key and value rows asked from the first **eight** owners in a ring of sixteen | PERF-124: +2.6%, exact; sixteen was slower | **yes**, in rings of more than eight; rings of four and eight keep all their owners (`default_qkv_owners`) |
| The prompt's query, key and value rows asked from the owners | PERF-128 and PERF-129: +1.6% and +2.1%, exact, in the ring of sixteen | **yes**, in rings of more than eight (the one it was measured in); a ring of four or eight keeps the session peer's matrices until it is measured there (`default_prompt_qkv`) |
| Expert worker threads up to **four** | PERF-097 to PERF-099: +5.3% to +8.2%, identical bits, and every campaign since ran four | **yes**, never more than the CPUs the process is given (`default_expert_threads`); the dense projections stay at two (memory bandwidth) |
| Every expert on **two** owners | PERF-116, PERF-122, PERF-123: +18% in a ring of four, 1.36 times four owners in a ring of eight | **not yet**: it doubles the experts' memory on every node, and the placement of the second copies by the memory each peer has (ADR 0071) is not built. It becomes the default where the node has the memory, as a feature, not as a flag flipped |
| Approximate experts, neuron selection | ADR 0079, ADR 0082: not exact, or slower | no, and not a candidate |
| The attention output rows from the owners | PERF-125: 1.8% slower | no |
| The prompt rows from all sixteen owners | PERF-129: slower than from eight | no |
| The profile of the phases, the reference arithmetic, rows on the session peer, threads started per call | measurement and comparison controls | off |

An explicit value always wins over a default: `qkv_owners`, `prompt_qkv` (true or false), `prompt_qkv_owners`, `expert_threads` and `libc` in a job spec, and the matching laboratory variables on the binaries. A spec that says what the earlier campaigns said runs what they ran.

## What was changed

- `report::default_qkv_owners`, `report::default_prompt_qkv` and `report::prompt_qkv(owners, possible)` in the owner and the session peer: both sides compute the default from the number of owners, so they always agree; `MESH_LAB_PROMPT_QKV=0` turns the prompt rows off, `=1` forces them (and fails if the rows are not on the owners, the threads are started per call or a text is scored).
- `threads::default_expert_threads` (four) for the expert kernels, `default_threads` (two) unchanged for the dense ones.
- The cloud job knows the defaults: `default_qkv_owners` and `default_prompt_qkv` decide what a result must report (a ring of sixteen must report eight owners for the rows and the prompt rows from the owners unless the spec says otherwise), the owners' expected expert threads are `min(4, CPUs)`, and `prompt_qkv` may be `false`.
- Tests: the unit test of the defaults per ring, the expert thread test, and the job's tests rewritten for the new defaults (a result that says other than what the defaults ask is refused, in rings of sixteen and of eight).

## What is not verified, and the run that would verify it

Each default was measured alone, in the ring it applies to. **The combination without any switch has not been run on the model.** The run: sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, every expert on two owners (the explicit `replicas` of the laboratory), three prompts of 8 generations of 32 tokens, in three settings with the owners restarted between them:
**A**, the earlier campaigns' explicit values (`libc` gnu, `qkv_owners` 8, `prompt_qkv` false, `expert_threads` 4); **B**, no field at all (everything default); **A** again. The job's own checks show which values the owners and the session peer reported.

- **Prediction.** B has the logits of the earlier campaigns in all three repetitions (97%). B over the mean of the two A runs: **1.018** (range 1.00 to 1.035), all of it from the prompt rows (PERF-129: 1.021 pooled); the rows from eight owners, the four expert threads and the glibc set are the same values in A and B, so they cannot differ. The two A runs within 1% of each other.
- **Rule.** The defaults are confirmed if all runs are exact, the owners and the session peer reported the values the defaults say, B over A is at least 1.00 on average and no repetition is below 0.99. If B is slower on average, the prompt rows' default is withdrawn; if a run is not exact, the defaults are not confirmed and the report says which value differs.
- **Limits.** One CPU family, one ring size, three prompts; the rings of four and eight are not covered (their defaults are the earlier behavior). One launch of about 30 minutes, about USD3.2 in the estimate; the credit gate is checked before it.

## Result and decision

[PERF-135](../benchmarks/defaults-together.md), sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, one launch of 29.5 minutes (at most USD2.58), nine runs. **All nine have the logits of the earlier campaigns** (predicted at 97%), and the owners and the session peers reported what the defaults say: four expert threads on all 48 owner starts, the attention rows from 8 owners, the prompt rows from the owners in the defaults setting only, the glibc set everywhere.
**Defaults over explicit: 1.026, 1.035 and 1.030, 1.030 on average** (predicted 1.018, range 1.00 to 1.035; no repetition below 0.99 held at 1.026). The two explicit runs were within 1% in two repetitions and 1.05% apart in the third, a hair over the prediction. By the rule **the defaults are confirmed together**; nothing is withdrawn.
One thing is not explained: the explicit runs make 43.5 tokens per second, 9% below the same glibc configuration of PERF-134 (47.7), with the lane waits of its musl runs; the comparison inside the launch is not affected, and the next campaign carries a musl and a profile setting to find out. Still open: the prompt rows in rings of four and eight, and every expert on two owners as a default where the node has the memory.
