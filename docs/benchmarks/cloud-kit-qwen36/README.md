# The cloud kit of Qwen3.6-35B-A3B (ADR 0103, steps 5 and 6): node files, quality and the ring of 16 run on 2026-11-28

> **Scope.** This folder keeps the experiment's own scenario makers, summarizers and scorers. The launch, staging and readiness scripts that provisioned the rented machines are not published; the README still names them where it describes what was run.

Prepared 2026-11-28 on the owner's go ("Yes, prepare it"). The working copy is `.local-lab/qwen36/` (not committed: it also holds the account's configuration, the Linux programs, the downloaded tokenizer files and the records of a run); the scripts here are copies for the record. Run everything from the repository root with `.local-lab/cloud-tools/Scripts/python.exe -I` unless noted.

## The two launches

1. **Node files and quality** (`run_bundles.py` through `run_guarded_bundles.py`): one non-interruptible 16 vCPU / 128 GiB (AMD EPYC 9R14). The stack's download function brings the 26 shards (71.9 GB) and `config.json`, each checked against its pinned SHA-256; `qwen36-ring-bundle` writes the 16 node files (about 5.3 GB each, by arithmetic), copied server side into the persistent bucket (about 85 GB, about USD 2 a month until deleted); then `qwen36-quality-check` measures each shortcut on the real weights against the exact ring (16 shares as threads of one process, 8 texts of 384 tokens). Variants: the 8-bit wire alone; the integer split of the Nano; the same with head, router and down rows at 7 bits; everything on by default; mixers at 7 bits; only the experts on integers.
2. **The ring** (`run_ring_bundles.py` through `run_guarded_ring_bundles.py`): sixteen non-interruptible 4 vCPU / 16 GiB (AMD EPYC 9R14) (16 GiB; 4 vCPU / 32 GiB (AMD EPYC 9R14), 32 GiB, until 2026-12-02) from the node files, 16 scenarios on real prompts (`make_inputs.py`): exact first (BF16, float32: the text and the speed of the faithful model), then the wire alone, then everything on, then one setting changed at a time (read-ahead, 2 threads, pieces, busy polling, an emulated gigabit card), a long prompt, and the first scenario again.

**Modeled maximum** (pilot estimate, 2026-11-28, taxes and delayed deletion excluded): USD 7.02 for the first launch, USD 7.95 for the second. Expected spend is lower (about USD 5 to 6 together, derived from the hourly prices and the expected minutes; not measured).

## First launch (2026-11-28, PERF-255) and the quality rerun

The node files were built and kept; the 8-bit wire passed; the integer variants failed on Linux's limit of memory areas. The quality job now raises it and the rings are built in parallel. To measure the integer variants only: `QUALITY_ONLY=1` with `run_guarded_bundles.py` (checkpoint brought again, no node files written; the same readiness and the owner's go). Modeled maximum as the first launch (USD 7.02), expected about USD 1 (derived).

## The quality of the integer variants and the ring (2026-11-28, PERF-256 and PERF-257)

The rerun with `QUALITY_ONLY=1` measured the five integer variants: all inside the quality rule. The ring of 16 then ran its 16 scenarios from the node files; every node agrees. Speed, where a token goes and the anomalies are in the [performance index](../performance-index.md). Both launches left the account empty.

## Groups of four against the butterfly (2026-11-28, PERF-258)

The same ring and node files with 21 scenarios ([make_groups_scenarios.py](make_groups_scenarios.py), from the first run's prompts): the two exchanges in the order A B B A on three prompts, a long prompt, the emulated gigabit and 4 threads. About USD 1.1 (derived). One stall at the first use of the new links ([PERF-259](../performance-index.md)). The account was left empty.

## The long-context runs (2026-11-29, PERF-260 and PERF-261): ring and quality done, the account left empty

- Quality (`QUALITY_ONLY=1`, one 16 vCPU / 128 GiB (AMD EPYC 9R14)): `plan.py`'s variants are now the program's default, the sums in groups of four, the BF16 attention cache, and both.
- Ring: [make_context_scenarios.py](make_context_scenarios.py), everything in groups of four: the stall of PERF-259 again with the waits recorded, 4,000 tokens with float32 and BF16 caches at 1, 2 and 4 attention threads (all six and back), a short prompt, 8,000 tokens.

## The default exchange changed (2026-11-29)

Since the owner made it so, `qwen-ring-node` takes groups of four unless a run or scenario says `"radix": 2` (or sends its messages in pieces). A kit scenario that does not name `radix` (those of `make_inputs.py`, used for the first ring run) ran by the butterfly then and runs by groups on a program built now. The comparison scripts ([make_groups_scenarios.py](make_groups_scenarios.py), [make_context_scenarios.py](make_context_scenarios.py)) name it in every scenario.

## The stall hunt (2026-11-29): prepared, NOT launched

[make_stall_scenarios.py](make_stall_scenarios.py) writes 40 scenarios (five blocks of a 4,000-token prompt and seven short ones, the program's defaults); each node's result now holds what its system counted as dropped ([PERF-259](../performance-index.md)). Read the results with [stall_look.py](stall_look.py). A ring run only (phase 2): the node files are in object storage.

## The next ring run (2026-11-29): prepared, NOT launched

[make_next_scenarios.py](make_next_scenarios.py): 39 scenarios. A 4,000-token prompt read at an emulated 1 Gbit/s with a switch five ways (whole butterfly as before, halved, in parts, both, both with 3 threads), each twice in mirrored order; the same before and after on the fast network; writing at the emulated 1 Gbit/s one at a time, with right and wrong guesses given from outside, with the real lookup (PERF-263), and right and wrong with the sums one after the other (PERF-266); then the stall hunt (PERF-259) in the room left (two blocks). The quality job (one machine) takes the 4- and 5-bit formats and the BF16 cache on the eight texts and on one of 4,096 tokens (PERF-264; make_long_text.py). [stall_look.py](stall_look.py) also prints each prompt's computing and exchanging. It replaces the stall-only set of [make_stall_scenarios.py](make_stall_scenarios.py).

## The run after that (2026-11-29, PERF-264, PERF-268, PERF-270): launch 1 done, the ring (launch 2) NOT launched

Launch 1 (node files and quality) ran on the owner's "Lancio 1": the 16 split node files are in the persistent bucket (89 GB) and every variant is inside the quality rule ([PERF-270](../performance-index.md), [result](../qwen36-quality-run5.json)). The same evening, at the owner's word, the plain Qwen node files and the Nemotron's were deleted from the bucket. The ring launch needs the owner's go.

Node files that split the attention (`SPLIT_ATTENTION` in plan.py; about 88 GB more in the persistent bucket until deleted). Quality on the real weights: the default, the split, the 8-bit cache with the split, and everything together (the 4-bit wire, the 8-bit cache, the split, leaving out 0.001 and 0.01 of each head's weight), each line with what was kept and read. Ring ([make_split_scenarios.py](make_split_scenarios.py)): the 4-bit wire when writing, and prompts of 16,000 and 32,000 tokens whole, split, with the 8-bit cache and with everything. **Not in it:** writing after a context near 262,144 positions (reading it would take over an hour, derived, [PERF-272](../performance-index.md); a way to fill the cache for timing is not built). The static programs must be rebuilt from this code first. Needs the owner's go with the figure.

## The draft head and the new defaults (2026-11-30, PERF-281 and PERF-282): launched, the account left empty

A quality-only launch (`QUALITY_ONLY=1`, one 16 vCPU / 128 GiB (AMD EPYC 9R14)): the node program's choices of PERF-277 on the real weights (the 8-bit cache whole and split from the start, the 4-bit wire), and how often the model's draft head is right (`/draft-4`: on the exact ring and on the two split variants, the ring writes 128 tokens after every text's first 256 and the head drafts 4 before each). make_draft_texts.py adds 4 chat requests to the nine texts (run it after `make_long_text.py`). Ran on the owner's "Yes, launch" ([result](../qwen36-quality-run6.json)); about USD 2 and VAT.

## The all-layers check against transformers (2026-12-06/07, R6, PERF-360): two launches, the second passed, the account left empty

One non-interruptible node of the census kind (no node files, no ring): the stack's download function brings the pinned checkpoint (27 files, 71.9 GB) and 23 wheels (torch 2.15.0+cpu, transformers 5.24.1 and what they need, for Python 3.13) listed in `cloud-pilot/full_checkpoint/sources-qwen3.6-35b-a3b-real-check.json` (50 files, each checked against its pinned SHA-256); the node installs Python 3.13 from its package repository through the object storage gateway endpoint (`qwen-real-python`), then `qwen-real-start` runs `docs/benchmarks/qwen36-streamed-reference.py` (the float32 reference, one layer at a time) and the static program `qwen36-real-check` (`crates/mesh-model/examples/qwen36-real-check.rs`) as a systemd unit with a memory limit given by the spec. The launcher polls the unit's status, collects `real.json`, the program's output, the reference's log and its tensors through the upload job, and deletes the stack.

Files (record copies; the working copy is `.local-lab/qwen36/`, not committed): plan.py (the `REAL_*` constants: 32 vCPU / 256 GiB (AMD EPYC 9R14), rate ceiling 2.60, memory limit 235 GiB, lease 110 minutes, check 50 minutes, 32 threads), config_for.py (`config_real_check`), runtime_real.py, readiness_real_check.py (read-only: quote, quota, manifest, the modeled envelope of USD 9.29), run_real_check.py (the launcher, made from `run_bundles.py`), run_guarded_real_check.py, launch_real_check.ps1, [lookup_wheels.py](lookup_wheels.py) (finds the wheels' hashes and sizes). The static program is built in WSL for `x86_64-unknown-linux-musl` from the committed crates (`cargo build --release --offline --target x86_64-unknown-linux-musl -p mesh-model --example qwen36-real-check`; the working copy's `build_binary_real.py` does it); the launcher refuses a binary that is not built from the committed files.

**Launch 1** (16 vCPU / 128 GiB (AMD EPYC 9R14), 128 GiB, unit limit 120 GB) **failed**: the unit ended while the Rust model was being built (no journal survived: cause unproven, probably memory, since the loader holds the 67 GB of BF16 weights and then builds from them) and the launcher stopped on its own upload limit ("job bounds": 900 s asked, 1,200 to 3,600 s allowed). **Launch 2** (32 vCPU / 256 GiB (AMD EPYC 9R14), 256 GiB, limit 235 GiB, upload limit 1,200 s; `census-status` also returns the journal's last lines): passed, 23:32 to 23:55 UTC on 2026-12-06. The launcher refuses to start twice on the same records (`launch-requested-real.json`, created exclusively), so each launch's records are moved to their own folder after it. Results and costs: [PERF-360](../performance-index.md); raw files [qwen36-real-all-layers](../qwen36-real-all-layers/qwen36-real-all-layers-results.json) (the temporary bucket's name left out).

## Before a launch

- DONE 2026-11-28 (the owner: "Si, scaricali"; each checked against the Hub's listing; the real config.json is accepted by the Rust reader; dry run with the real inputs passed): five small files of the pinned revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7` into `download/` (**ask the owner**): `tokenizer.json` (12.8 MB), `tokenizer_config.json`, `chat_template.jinja`, `config.json`, `generation_config.json`.
- `make_sources.py` (writes `cloud-pilot/full_checkpoint/sources-qwen3.6-35b-a3b.json`; commit it), `make_inputs.py` with the reference venv (scenarios and quality texts), `dryrun.py`.
- `build_binary.py` if the crates or apps changed, an cloud login, `readiness_bundles.py`, the owner's go with the figure in `OWNER_LAUNCH_WORDS`.

## Rehearsed

- `dryrun.py` with stand-in inputs: passed.
- `rehearse_cloud_path.py` on Linux (WSL), the shipped static programs through the nodes' own commands, a stand-in of the real widths: node files, quality check with every variant, 16 nodes with the sixteenth 15 s late, 16 scenarios, every node agreeing: **passed** ([PERF-253](../performance-index.md)). It runs the links at 1,436 bytes a datagram: this PC's WSL drops datagrams above 1,500 bytes on its loopback. The program was run with 8,192-byte datagrams on Windows (2 nodes, same tokens).

**Not rehearsed:** the launch scripts against cloud (they are the Nano's with the changes listed in them), the real checkpoint's names (the loader refuses a checkpoint whose names differ), the real tokenizer's prompts.

Results are read with `summarize.py quality|ring`.
