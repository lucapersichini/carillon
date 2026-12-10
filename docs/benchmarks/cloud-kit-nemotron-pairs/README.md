# Cloud kit: the pair screening and the quality of the integer stack by parts (PERF-231)

> **Scope.** This folder keeps the experiment's own scenario makers, summarizers and scorers. The launch, staging and readiness scripts that provisioned the rented machines are not published; the README still names them where it describes what was run.

**2026-11-28:** the kept checkpoint of Lightning this kit copies is no longer in the persistent bucket (deleted at the owner's word); it has to be brought from its source again first.

One non-interruptible 16 vCPU / 128 GiB (AMD EPYC 9R14), the kept checkpoint of Nemotron 3.5 Lightning (copied server side from the persistent bucket), `nemotron-check` (a static Linux build) on two texts of the pinned corpus.
`plan.py` says what is measured: `PAIRS = 'screen'` (every adjacent pair of layers on the same input, then the best 1 to 14 together, on the integer stack of the base) or `CHAINS` (the integer stack by parts, `--chain`).
Run from the repository root, in this order: `texts.py` (the two texts as safetensors), `build_binary.py` (WSL, the repository clean in `crates/` and `apps/`), `readiness.py` (read-only, fresh for 30 minutes),
then `run_guarded_pairs.py` with `OWNER_LAUNCH_WORDS` set to the owner's own words; `summarize_pairs.py RESULT.json` reads `ring-<name>-0.json`. The scripts expect to run from `.local-lab/nemotron-pairs/`
(the Linux binary and the texts are not committed) and need `.local-lab/cloud-reuse-audit/sdk_tools.py` and `.local-lab/cloud-generation-checks/full-current.json` (the launch tools rebuilt on 2026-11-24).
Shell scripts need LF line endings (WSL). The job is `pairs-start` in `cloud-pilot/full_checkpoint/census.py`.
