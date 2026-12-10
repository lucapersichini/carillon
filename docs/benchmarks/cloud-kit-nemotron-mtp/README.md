# Cloud kit: the Lightning draft layer on the real checkpoint (2026-11-22)

> **Scope.** This folder keeps the experiment's own scenario makers, summarizers and scorers. The launch, staging and readiness scripts that provisioned the rented machines are not published; the README still names them where it describes what was run.

What it measures: how often the draft layer (MTP) of Nemotron 3.5 Lightning guesses the tokens the model itself continues with, on the real checkpoint (65.8 GB BF16, revision `a9904d24…`),
so that "does Lightning make guesses cheap enough to matter on the ring" is a number and not a derivation. The trunk of Lightning has the shapes of the Nano's (same speed by construction); only the acceptance is open.

Where it runs: ONE non-interruptible 16 vCPU / 128 GiB (AMD EPYC 9R14) (the census kind of the pilot), about one hour, about USD 1 (the pilot's modeled maximum is printed by `readiness.py`).
The program is `crates/mesh-model/examples/nemotron-mtp-acceptance.rs` (a static musl build, `build_binary.py`); the node job is `mtp-start` in `cloud-pilot/full_checkpoint/census.py`,
served by `ring-status` and `ring-upload`. The prompts (`prompts.json`) are text, tokenized on the node by the checkpoint's own `tokenizer.json`.

Order (from the repository root, kit copied to `.local-lab/nemotron-mtp/`):

1. `python .local-lab/nemotron-mtp/build_binary.py` (clean repository in `crates/` and `apps/`; one build folder, the old build deleted first).
2. `python .local-lab/nemotron-mtp/dryrun.py` (offline: the manifest against the Hub's file list, the template, the runtime tarball, the node job's spec with fake shell calls, the lease's minutes).
3. `python .local-lab/nemotron-mtp/readiness.py` (read-only cloud check; needs a full sign-in; writes `readiness.json`, fresh for 30 minutes).
4. With the owner's go in `OWNER_LAUNCH_WORDS`: `python .local-lab/nemotron-mtp/run_guarded_mtp.py`.
5. `python .local-lab/nemotron-mtp/summarize.py .local-lab/nemotron-mtp/campaign/results/ring-mtp-1-0.json` (what it says, then what it would be worth on the ring, derived from the measured pass and row costs).

`make_sources.py` wrote `sources-nemotron-3.5-lightning-30b-a3b.json` from the Hub's file list at the pinned revision (`lightning-tree.json`: sizes and the SHA-256 of every LFS file) and from the two small files that are not in LFS,
whose hashes were computed from copies fetched once (`config.json` 2,352 bytes, `model.safetensors.index.json` 612,207 bytes).
