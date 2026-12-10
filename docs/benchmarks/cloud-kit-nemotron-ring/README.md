# The cloud kit of the ring of the real Nemotron (ADR 0102 phase 3, PERF-213)

> **Scope.** This folder keeps the experiment's own scenario makers, summarizers and scorers. The launch, staging and readiness scripts that provisioned the rented machines are not published; the README still names them where it describes what was run.

**2026-11-29:** the Nano's node files are no longer in the persistent bucket (deleted at the owner's word); a ring run from them has to build them again first.

The operator's scripts of the sixteen-machine run of `nemotron-ring-node`, kept here for the record: the working copy is `.local-lab/nemotron-ring/` (not committed: it also holds the account's configuration, the build of the Linux binary, the
tokenizer and the records of a run). Run everything from the repository root with `.local-lab/cloud-tools/Scripts/python.exe -I`.

1. `build_binary.py` builds the static Linux node in WSL from the committed files and records the commit and the SHA-256 (`ring_binary.py` refuses a binary older than the crates).
2. `prompts.py` makes `scenarios.json` from real text through the model's pinned `tokenizer.json` (the `tokenizers` package).
3. `dryrun.py` (offline: the pilot's validation, the envelope, the template, the tarball, the specs against the node's own code, the lease) and `rehearse_local.py` (the node side for sixteen nodes with the real programs on this PC, over a stand-in checkpoint of the real widths from `make-real-width`).
4. `readiness.py` (read-only: the cloud login, an empty account, the vCPU quota, the quote, the envelope; fresh for 30 minutes).
5. `run_guarded_ring.py` with `OWNER_LAUNCH_WORDS` set to the owner's words launches (`run_ring.py`): temporary role, a stack of sixteen nodes, the checkpoint once into the bucket, every node reads it and keeps its share,
   the ring runs the scenarios, the results are collected, the stack and the role are deleted and verified. Needs a FULL cloud sign-in in the hour before (a re-login can inherit the end of an older browser session).
6. `summarize_ring.py RESULTS_DIR [NAME] [--text]` reads the sixteen results: the tokens a second, where a pass went, the nodes' spread, the agreement of the continuations.

The node's commands are `ring-prepare`, `ring-start`, `ring-status` and `ring-upload` in `cloud-pilot/full_checkpoint/census.py` (tested in `cloud-pilot/tests/test_model_census.py`).

## The bundles (2026-11-22): a node's sixteenth of the model as a file

A node that starts from `nemotron-ring-node --bundle` reads 4.5 GB instead of the checkpoint's 63 GB (the first run spent 208 s of every node on that read and 6 minutes more on copying the checkpoint to each disk).
`bundle_store.py` is the persistent bucket (created once with the owner's go). `readiness_bundles.py` then `run_bundles.py` (with `OWNER_LAUNCH_WORDS`) build the 16 bundles once on a
census-kind node and copy them server side to that bucket; `readiness_ring_bundles.py` (`RING_MARKET=spot` or on-demand) then `run_ring_bundles.py` run the ring from them (the bundles are copied server side into the stack's
bucket while the nodes come up, every node fetches and verifies its own). `dryrun_bundles.py` and `rehearse_local_bundles.py` are the offline and the local rehearsals. interruptible needs a interruptible vCPU quota of 64 (32 on 2026-11-22).

**Done 2026-11-22 (PERF-216):** the bundles were built once (16 x 4.66 GB in the persistent bucket, 189 s on one 16 vCPU / 128 GiB (AMD EPYC 9R14), about USD 0.4); the account was verified empty afterwards. The first ring run from them is not done.

## One build folder (the owner's rule, 2026-11-22)

The project is built into ONE folder per target and nowhere else: `target/` on Windows, `/opt/mesh-moe-nemotron-target` in WSL for the static Linux programs (`build_binary.sh`). A new build deletes the old build of the project's own crates there first (the libraries of other people stay, they do not change); no per-build folders, no copies of `target`, no other `CARGO_TARGET_DIR`. The rehearsals delete their temporary folder (the nodes' copies of the bundles, 4 GB) when they end and say if it is still there.

**Done 2026-11-22 (PERF-218):** the rows experiment ran from the bundles (16 non-interruptible nodes, 25 scenarios, setup 6 minutes, about USD 1.8): `make_rows_scenarios.py` makes the scenarios, `summarize_rows.py` reads the results (`nemotron-ring-rows-summary.txt`).

**Done 2026-11-22 (PERF-219):** the verification run (23 scenarios, each lever a switch of the same run: the rollback `copy` or `replay`, busy polling, the exchange `ping`): setup 6 minutes, the nodes lived 11 minutes, about USD 0.9. `make_verify_scenarios.py` and `summarize_verify.py` (`nemotron-ring-levers-summary.txt`).

**Done 2026-11-22 (PERF-220):** the re-measure with busy polling as the default (13 scenarios, the nodes lived 11 minutes, about USD 0.9): `make_default_scenarios.py`, `summarize_default.py` (`nemotron-ring-default-summary.txt`). Mixed result: see PERF-220.

**Done 2026-11-22 (PERF-221):** the counterbalanced repeat of the 4-row busy polling comparison (17 scenarios, the nodes lived 10 minutes, about USD 0.8): busy polling is faster in every comparison. `make_repeat_scenarios.py`, `summarize_repeat.py`.

**Prepared 2026-11-22 (PERF-223):** the cloud check of the two compute levers (the experts on 1 thread against 2, the kernel's 4 inputs against 2 at a time; 25 scenarios, each pair A B B A): `make_experts_scenarios.py`, `summarize_experts.py`; rehearsed locally, not launched (a new cloud sign-in and the owner's go).

**Done 2026-11-22 (PERF-224):** the cloud check of the two compute levers (25 scenarios, the nodes lived 12 minutes, about USD 1.0): the experts on two threads and the kernel's chunk change nothing or make it worse on the cloud's nodes; defaults kept.
