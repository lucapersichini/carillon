# The prompt's query, key and value rows asked from the owners: 1.6% faster, every bit the same, below the margin fixed beforehand

2026-11-03, thirty-seventh campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-128](performance-index.md). [PERF-127](exact-vector-paths.md) left the prompt step of a generation at 107 ms, 3.3 ms of the 23.9 ms a reported token, with about 41 ms of it in no phase. This campaign
asks the owners for the prompt's query, key and value rows, all the tokens of the prompt together, instead of computing them on the session peer, and compares the two on the same nodes ([ADR 0089](../adr/0089-prompt-rows-from-the-owners.md); the prediction and the rule were written before the run).
Machine-readable summary: [prompt-qkv-results.json](prompt-qkv-results.json); raw files stay in ignored local storage.

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (binaries and job at `e5fadf4`), original BF16 OLMoE, every expert on two owners (128 experts a node), the query, key and value rows from the first 8 owners, the output projection on the session peer, the side-by-side paths of PERF-127, the profile of the phases on in every run.
The change is in the session peer's code only (the owners already served the request): a chunk of several tokens takes its three matrices' rows from the 8 owners with the multi-token request that already existed, each owner reading its rows once for all the tokens, and the answers join token by token.
Three settings, the owners restarted between them: the prompt rows from the **session peer's own matrices** (the present default), from the **owners** (`MESH_LAB_PROMPT_QKV=1`), from the own matrices again; in each, one user generated 8 times 32 tokens, three repetitions on nodes 0, 1 and 2 with their prompts.
The job checked that the report said which setting ran and, for the owners, that the prompt asked once per layer of every generation (128 requests).

## Result: the logits are those of the earlier runs, to the bit, and the user is 1.6% faster

| Prompt rows from | Tokens per second (nodes 0, 1, 2) | Over the own matrices |
|---|---|---:|
| own matrices (first run) | 40.08, 39.05, 40.38 | |
| own matrices (second run) | 39.89, 39.04, 40.52 | |
| **owners** | **40.51, 39.72, 41.14** | **1.013, 1.017, 1.017** (mean **1.016**) |

**All nine runs give the logits of the earlier runs (four, eight and sixteen owners) bit for bit.** The two own-matrices runs agree within 0.5% (0.9953, 0.9998, 1.0033). By the rule written beforehand (1.02 on average, no repetition below 1.00) the gain is **exact but below the margin**:
the prompt rows from the owners **stay in the code as an option and are not the default**.

## Where the time goes (the prompt step of a generation, milliseconds; the profile of three repetitions)

| Phase | Own matrices | Owners | Predicted for the owners |
|---|---:|---:|---:|
| **query, key and value rows** | 34.5 | **19.6** | 7 |
| experts | 52.3 | 51.9 | |
| output projection (local) | 8.4 | 9.4 | |
| router, head, observer, norms, rotation, scores, sums | 8.3 | 8.1 | |
| in no phase | 5.4 | 5.8 | |
| **the prompt step** | **109.0** | **94.7** | **75** |

Per layer, the rows take **2.16 ms** on the session peer's own matrices and **1.23 ms** from the owners. A decode step (one token) takes 0.33 ms a layer for the same rows from the same owners, and the decode step is the same in both settings (22.37 and 22.43 ms).
Saved: 14.3 ms a generation, 0.45 ms of the reported token.

## The prediction missed on the owners' side

The ADR predicted the rows at about 7 ms a generation from the owners (0.4 ms a layer: the 0.2 ms a message costs plus about 0.2 for reading and computing), the prompt step at 75 ms and +4.4%. The own matrices came out near the prediction (34.5 ms, predicted 38 to 42), and the 41 ms of PERF-127
that were in no phase are now explained: 34.5 ms of them are these rows and 5.4 ms remain. The owners took **19.6 ms, not 7**: 1.23 ms a layer.

What the numbers say about why: the same owners answer a one-token request in 0.33 ms a layer and a five-token request in 1.23, so **each extra token costs each owner about 0.22 ms a layer** for its 768 rows. The work is a dot product per token, so it grows with the tokens; I had priced the request as a message plus one read, as if the tokens were free.
What they do not say is how the 1.23 ms divides between the owners' computation, the 41 KB sent to and the 15 KB returned by each of eight owners, and the join: the owners were not timed in this campaign. The next step, if any, has to measure it before it predicts.

## What it means

- **A free, exact 1.6%, not worth making the default by the rule fixed beforehand.** The switch and the code stay; the default is unchanged.
- **The marginal token is not free in this request.** If several tokens go through a layer together for any reason (a longer prompt, or verifying guessed tokens in one pass), the query, key and value rows cost each owner about 0.22 ms a layer for each token beyond the first, against 0.33 for the first. That is a quarter less than asking token by token, not a tenth of it.
  This bears on the candidate "fewer messages per layer for the same tokens", whose gain this campaign makes smaller than I had assumed.
- **Candidate, not decided:** the prompt's rows asked from all 16 owners (each holding a sixteenth of the rows besides its eighth for the decode steps) would halve each owner's share of the computation; a rough estimate is 0.7 to 0.8 ms a layer and +3% on the reported speed. It needs a new prediction and rule before it runs.

## Limits

One CPU family, three repetitions, one launch; the prompts are four to six tokens (a longer prompt makes the own matrices slower in proportion and moves the balance toward the owners); one user, so the owners were idle during the prompt (with several users the owners' time for these rows competes with their experts, which this campaign does not measure);
the campaigns are not comparable in absolute terms (the decode step was 21.2 ms in PERF-127 and 22.4 here, on other nodes), only the settings inside one. 26.8 minutes from launch to verified cleanup (compute, disks and endpoints at most USD2.34). The credit gate was checked before the launch (USD107.21 remaining, estimated unposted spend USD65.55, campaign at most USD13.53);
billing is not final and this is not an invoice. Cleanup verified: no instance, no volume, no endpoint, no stack, temporary role deleted (the supervisor's record and a separate read of the account).

## Correction (PERF-129, same day)

The explanation above, that the owners' computation grows with the tokens ("a dot product per token"), was a guess and is wrong. [PERF-129](prompt-qkv-sixteen-owners.md) timed the owners: an owner's computation is 0.074 ms for a one-token request and 0.22 ms for five, 0.04 ms for each extra token, a sixth of the 0.22 ms a layer for each extra token that the session peer sees.
The measurements of this report stand; most of the extra cost is outside the owners' computation (sending, waiting, joining). The 8-owner rows were 1.021 in PERF-129 against 1.016 here.
