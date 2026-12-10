# With nothing set, the ring of sixteen runs the defaults together: every bit the same and 3.0% faster than the explicit values of the earlier campaigns

2026-11-03, forty-third campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-135](performance-index.md). [ADR 0095](../adr/0095-what-is-fast-and-exact-is-the-default.md) (the owner's rule: whatever is faster and exact is the default) put the attention rows from eight owners, the prompt rows from the owners and four expert threads into the runtime as defaults, each measured alone in the ring it applies to.
The combination without any switch had not been run on the model; the ADR wrote the prediction and the rule of that run before it. Machine-readable summary: [defaults-together-results.json](defaults-together-results.json); raw files stay in ignored local storage.

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (Linux), every expert on two owners, one user, three prompts of 8 generations of 32 tokens, in three settings with the owners restarted between them:
**explicit**, the values of the earlier campaigns written out (`libc` gnu, `qkv_owners` 8, `prompt_qkv` false, `expert_threads` 4); **defaults**, no field at all in any owner or user spec; **explicit again**. The `init` of every node also went without a `libc` field. Binaries built from the committed tree (`d9072e9`, nothing uncommitted), glibc set, sha256 of the user `b5a78fbdfc68…` and of the owner `d9c27a2be09c…`; the summary refuses a run whose reported file or values are not those asked for.

## Result: all nine runs have the logits of the earlier campaigns, and the defaults are 3.0% faster

| Setting | Prompt 0 | Prompt 1 | Prompt 2 | Logits equal to the earlier hashes |
|---|---:|---:|---:|---|
| explicit | 43.67 | 42.60 | 44.29 | 3 of 3 |
| **defaults** | **45.05** | **44.02** | **45.36** | **3 of 3** |
| explicit again | 44.11 | 42.47 | 43.82 | 3 of 3 |

Tokens per second. **Defaults over the mean of the two explicit runs: 1.026, 1.035 and 1.030, 1.030 on average**; no repetition near 0.99. What every role reported is what the defaults say: all 48 owner starts ran **four expert threads**, the attention rows were asked from **8** owners in every run, and the prompt rows came from the owners (8 of them, 128 calls a run, 0.65 ms a call)
**only in the defaults setting**; every owner and session peer ran the glibc set with the hash of the build.

## Against the prediction written first (ADR 0095)

| What | Predicted | Measured |
|---|---|---|
| Every run exact | 97% | **yes, 9 of 9** |
| Defaults over explicit, on average | 1.018 (1.00 to 1.035) | **1.030**, in the range and near its top |
| No repetition below | 0.99 | **1.026** |
| The two explicit runs within 1% of each other | yes | 1.010, 0.997 and **0.990**: the third is 1.05% apart, a hair over |

The gain is larger than predicted from the prompt rows alone (PERF-129: 1.021). I do not know why; with the level of the nodes lower than before (below) the prompt, which is a larger share of a run when the step is slower, may take more of it.

## What does not add up: the level of the explicit runs is 9% below PERF-134

The explicit setting is the glibc configuration of PERF-134 with the same values, yet it makes 43.5 tokens per second against 47.7 there. A lane waits 188 to 206 us for an owner against 168 to 171 us then, and the session peer keeps 0.97 to 1.06 CPUs busy against 1.07 to 1.11; these look like the **musl** runs of PERF-134 (196 to 198 us, 41.2 to 43.4 tokens per second, 1.21 to 1.24 CPUs),
though the file that ran is the glibc one (the hash is checked). What differs: the binaries were rebuilt (the explicit setting runs the same values, and no path it takes was changed by the defaults), the step profile was on in PERF-134 and is off here, and the nodes are another draw of instances. Launch to launch the speed moved by 3% before (PERF-132 to PERF-134), not by 9%.
**This campaign cannot tell which of these it is.** The comparison inside the launch (defaults against explicit) is not affected: both settings ran on the same nodes, three times each. The next campaign carries a musl setting and a profile setting beside the glibc one, to decide.

## Decision

By the rule written beforehand (all runs exact, the reported values those the defaults say, defaults over explicit at least 1.00 on average and no repetition below 0.99) **the defaults are confirmed together.** Nothing is withdrawn; the prompt rows' default stays. Still open from the ADR: the prompt rows in rings of four and eight (not measured there, so the session peer keeps its own matrices), and every expert on two owners as a default where the node has the memory (it needs the placement by memory budget).

## The credit gate, corrected

The gate of this launch was computed with a corrected count, at the owner's request. cloud shows 99.96 USD remaining (read 16:51 UTC). The old count subtracted 73.09 USD for the campaigns of the last 72 hours, but cloud had already taken most of them off: the balance went from 135.87 (30 October) to 107.21 (3 November 07:11 UTC) to 99.96 (from 08:49), so they were counted twice.
A fit of 58 readings against the campaigns' own records gives a posting lag of about nine hours (a day fits worse: mean error 3.8 USD against 1.0), and the real remaining then is about 92. The gate now counts only what cloud cannot have taken off yet: the campaigns that ended after the latest reading of ours that showed another balance, less 24 hours of lag, at their estimate plus USD0.50 each:
40.98 USD for 19 campaigns, so 99.96 − 40.98 = 58.98 ≥ 2 × 13.53 (the envelope of this campaign) = 27.06. The function is `unposted_since_last_change` in the kit's `spend_bound.py`.

## Limits

One CPU family (`r7a`, AMD) and one distribution; a ring of sixteen only (rings of four and eight keep their earlier behavior and were not run); three prompts of four to six tokens, three repetitions of each setting; the level of the nodes lower than in PERF-134 for a reason not found. One launch, 29.5 minutes from launch to verified cleanup (30.5 from the temporary role): compute, disks and endpoints at most USD2.58, billing not final, not an invoice.
Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume, endpoint or stack; temporary role deleted).
