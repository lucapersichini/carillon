# How good Qwen3.6 on the ring is at writing code (roadmap R7): a fixed set of tasks with hidden checks

The question of [R7](../../roadmap-qwen-product.md#r7-quality-as-a-coding-agent): what the real model gives, through the ring as the program runs it, on coding tasks fixed before any answer is seen.
This folder is the set of tasks, the way they go to the ring, and the way the answers are scored. Results go to the [performance index](../performance-index.md) under their own ID.

## The tasks

`tasks/t01..t40`, ten in each of four tiers, Python 3.10 and the standard library only:

| Tier | What | Files |
|---|---|---|
| 1 | a small function or two, with an edge case a careless answer misses | t01-t10 |
| 2 | a standard algorithm or data structure with a twist (a stated tie rule, an error case) | t11-t20 |
| 3 | several requirements that interact, the kind of thing an agent is asked in real work (an evaluator, a parser, version ranges, a ledger) | t21-t30 |
| 4 | **fixing bugs**: a module of 40 to 120 lines with one or two real bugs and a user's report of the symptom; the answer is the whole corrected module | t31-t40 |

Each task file holds the prompt the model gets, the hidden checks (`check(ns)`), a reference solution that must pass them and mutants (plausible wrong answers, for the bug fixes also the original buggy
module) that must fail them; [harness.py](harness.py) says the format. The prompts state every behaviour the checks test; nothing unspecified is tested. The tasks were written for this check
(not taken from a public benchmark), so the model cannot have seen them; they are also few (40), so a difference of a task or two between runs is not a result. Two subjects come twice on
purpose, once to write and once to fix: word wrapping (t20, t32) and LRU caches (t11 weighted, t35 plain).

## Checked before any answer of the model (2026-12-07)

- [validate.py](validate.py) on all 40: every reference passes, every mutant fails, every sandbox control holds (258 runs, no problem; [record](validate-2026-12-07.json)).
- [rehearse_score.py](rehearse_score.py): 84 made-up answers through the tokenizer and score.py, all 84 expectations met.
- **A blind solve**: a separate solver (a Claude agent given the 40 prompts only, not the checks, references or mutants) wrote a solution to each; run against the hidden checks in the sandbox,
  40 of 40 passed ([result](blind-solve/result.json)), so the prompts are enough for a correct answer. It listed every point where it had to guess ([its notes](blind-solve/ambiguities.md)).
  Where the hidden checks test such a point, the prompt now says it (checks unchanged; the blind solutions had guessed right): t22, a malformed range raises even when an earlier alternative
  already holds, and a version written in the range keeps its prerelease while computed bounds have none; t30, a `*` after a backslash or inside brackets is not a wildcard, so `\**` is valid.
  The other guesses are on behaviour no check tests. The blind solutions themselves are kept locally, not here.

## Results

| Run | What | Passed | By tier (1 / 2 / 3 / 4) | Cut at the limit | Records |
|---|---|---|---|---|---|
| 2026-12-07, [PERF-361](../performance-index.md) | ring of 16, `default` (4-bit wire, drafts on), thinking off, greedy, 2,048 tokens | **23 of 40** | 6 / 6 / 4 / 7 | 5 | [run-2026-12-07](run-2026-12-07/) |
| 2026-12-07, [PERF-362](../performance-index.md) | the same, thinking on, 8,192 tokens, tiers mixed, 60 minutes | not run yet (4 answers with code) | — | 21 of the 25 reached (thinking unfinished) | [run-2026-12-07-thinking](run-2026-12-07-thinking/) |
| 2026-12-07, [PERF-366](../performance-index.md) | the same, the tokens drawn as the model card advises (temperature 0.6, top-p 0.95, top-k 20) | **2 of 25** (both answers with code pass) | 1 / 0 / 0 / 1 | 20 of the 22 reached (thinking unfinished); 3 not reached | [drawn-long-2026-12-07](drawn-long-2026-12-07/) |

Of the 17 failures of the first run, 11 are behaviours the prompt states (most in its own examples), 1 is borderline (t32) and 5 are answers cut at 2,048 tokens; PERF-361 lists them one by one.
With thinking on (greedy), the run reached 25 tasks and the thinking ended in 4 (t01, t04, t32, t36, after 4,092 to 6,527 tokens); of the 21 still thinking at 8,192 tokens, 4 were in a loop and 17 were still checking cases. `node0-reduced.json` there has, per answer, the thinking's length and the loop measure.
Of the 4, three end in an exact cycle (t35: 73 tokens repeated from written token 4,376 to the end; t06: 116 from 7,634; t26: 374 from 5,055); t22 rewrites the same functions again and again with small changes, no exact cycle.
With the tokens drawn (PERF-366), the run reached 22 tasks; the thinking ended in 2 (t01 after 5,329 tokens, t35 after 3,977) and none of the 22 ends in a loop; both answers pass every hidden check (run with the owner's yes). Greedy's answers with code have not been run, so the two ways are not yet compared on passing.

## The loops against the original code (2026-12-07, PERF-363)

The owner, after PERF-362: the 17 long thinkings were doing their work; find out why the 4 loop. The question: would the ORIGINAL model write the same loop, or did our ring's approximations (integer kernels,
4-bit wire; PERF-256 measured the defaults choosing the exact ring's top token at 92.4 percent of positions of the project's texts) lead it there? And are the ring's choices still right at 4,000 to 8,700 positions,
where PERF-360 checked only 16?

**The check** ([qwen36-teacher-forced.py](../qwen36-teacher-forced.py), sequences by [make_teacher_sequences.py](make_teacher_sequences.py)): each of the 4 prompts followed by the tokens the ring wrote is given to
transformers' own code on the real checkpoint (float32, one layer at a time, as in PERF-360); at every position, the original model's most likely token against the ring's, and how likely it finds the ring's.
In the cloud kit, `MESH_REAL_KIND=teacher` with the all-layers check's launcher (one 32 vCPU / 256 GiB (AMD EPYC 9R14)). Rehearsed on a random stand-in of the real layout: the streamed model against transformers' whole model, log-probabilities
within 4.8e-6 and the same top token at all 420 positions; a greedy continuation of the whole model agrees at 160 of 160 positions; the same with one token changed disagrees first at that token.

**How the result is read (written before the first run; [read_teacher.py](read_teacher.py) applies it):** for each sequence, the loop starts where the longest periodic tail of what the ring wrote starts (none for t22).
- *Our engine at long positions:* no fault is suspected when no ring token has an original probability under 1 percent and the agreement of the last band of 2,048 written tokens is at most 2 points below the
  first band's; otherwise a fault at long positions is suspected and is looked for before anything else.
- *The loop:* if the original model agrees at fewer than 99 percent of the positions inside the loop, the loop is held by our approximations (the original would leave it). If it agrees inside the loop and at all
  of the 200 positions before it, the original model enters and holds the same loop from the same text: the loop is the model's under greedy choice. If it agrees inside but not at all 200 before, the original
  holds the loop but whether it would enter it is not settled by this check (it would need the original model writing freely from before that point).
- Disagreements where both tokens are likely for the original (the ring's at 10 percent or more) are the kind the measured approximations make; they are listed, not read as faults.

**Result ([PERF-363](../performance-index.md), [records](teacher-2026-12-07/)):** run on 2026-12-07. Our engine: no fault suspected in any of the four (the original's top token is the ring's at 96.9 percent of 32,768 positions, the ring's never under 1 percent likely for it, agreement not falling with length). The loops: the original holds all three (3,816 of 3,816, 555 of 558 and 3,132 of 3,137 positions inside, the ring's token at a median probability of 1.0), but differs at 2 to 5 close choices in the 200 tokens before each, so whether it would enter them on its own is not settled.

**After it: the loop brake.** The chat interface now closes a thinking that writes one block three times in a row ([ring-chat](../../../apps/ring-chat/README.md#a-thinking-that-goes-round-in-circles)).
[check_loop_brake.py](check_loop_brake.py) tells its rule the tokens of these runs ([record](loop-brake-check.json)): it fires on t35, t06 and t26 at the third copy of their blocks and on nothing else,
here or in the 40 answers without thinking. These runs were made without it; how the model answers after it is not measured.
The 8,192 tokens of these runs were the check's own limit (and until 2026-12-07 the interface's default), not the
model's: the interface now lets an answer run until the model ends it or the context is full, and watches the answer for
loops too, with a bar of 1,024 tokens; schema v2 of the record tells it the 4 answers after a finished thought and the 40
without, and it fires on none.

## The sandbox

The model's code runs only in [sandbox.sh](sandbox.sh), in WSL (Ubuntu 22.04): no network (its own empty network namespace), no Windows drive or WSL mount (unmounted in its own mount
namespace), nothing it writes can be executed (`/tmp`, `/var/tmp`, `/dev/shm` fresh and `noexec`, which also keeps WSL's start of Windows programs out of reach), the user `nobody` with no new
privileges, 2 GiB of address space, files of 16 MiB, 64 processes, 20 s. [validate.py](validate.py) checks these limits with control programs every time it runs (and the same probes
outside the sandbox reach the network and see the C: drive, so the controls can fail). The checks run in the same process as the code: a hostile answer could fool its own checks (it could not
leave the sandbox). Running code the model wrote needs **the owner's yes each time**: `score.py` runs nothing without `--run-model-code`.

## How a run goes

1. `python -I docs/benchmarks/qwen36-coding/validate.py`: every reference passes, every mutant fails, the sandbox's controls hold.
2. `D:/mesh-moe-scratch/qwen-ref-venv/Scripts/python.exe -I docs/benchmarks/qwen36-coding/make_scenarios.py [--variants default] [--tokens 2048]`: the 40 prompts through the model's own chat
   template (thinking off: an empty `<think></think>`, one direct answer), as scenarios of the ring (`.local-lab/qwen36/scenarios.json`), greedy, until the end token or 2,048 tokens; `exact` (BF16
   weights, float32 sums and wire: the path checked against transformers in PERF-360) is the other variant, run before `default` when both are in one run (40 scenarios at most a run).
3. The ring of 16 of the cloud kit ([cloud-kit-qwen36](../cloud-kit-qwen36/README.md), `run_guarded_ring_bundles.py`): the owner's go and a figure first.
4. `D:/mesh-moe-scratch/qwen-ref-venv/Scripts/python.exe -I docs/benchmarks/qwen36-coding/score.py NODE0.json` writes the answers out to be read; with the owner's yes, `--run-model-code`
   runs them in the sandbox and gives the passes by tier and variant.

[rehearse_score.py](rehearse_score.py) rehearses step 4 with no model (the tasks' own references and mutants as answers, one answer without code, some cut at the limit).

## What this does not measure

One answer a task, greedy, without thinking, in Python: not an agent's loop (reading files, running tests, trying again), not the model's thinking mode, not other languages, not long contexts.
The agent itself (`apps/ring-chat`, pi with its approval gate) on the real model is a further step.
