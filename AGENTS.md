# Engineering measurements

Maintain `docs/benchmarks/performance-index.md` as the single index of observed
performance costs and optimization work. Whenever an experiment exposes a
material delay, failure timeout, regression or improvement, update its existing
entry or add a stable ID. Link the reproducible harness and raw results; record
hardware, timing boundaries, sample count and relevant limitations. Separate
measured causes from hypotheses, and avoid double-counting nested timings.
Retain unsuccessful experiments. Do not claim a speedup without comparable
executed measurements. Detailed reports and raw JSON remain supporting evidence,
not separate competing indexes. Record unmeasured costs explicitly as unmeasured.

# Optional feature documentation

Keep `docs/optional-features.md`, linked near the top of README, as the entry
point for every optional build/runtime/API/benchmark feature. A change adding
or altering an option must document its scope, default, exact activation and
deactivation, prerequisites/platform, interactions, resource/privacy effects,
tested behavior and limitations, with links to detailed docs and measurements.
Do not advertise library-only/benchmark features as normal CLI capabilities.
Distinguish implemented options from proposals; document regressions and flag
combinations that are rejected. Keep CLI help and this index consistent.

# Published test metadata

Publish generic Windows test descriptions. Anonymize real hostnames, account
names, local user paths, external endpoint addresses and organizational network
identifiers before committing artifacts or PR descriptions. Use documentation
addresses in examples and require explicit endpoints in external-host harnesses.
Retain numerical evidence and its technical limitations. Keep original access
details and unredacted capture files only in ignored local storage. Follow
`docs/benchmarks/metadata-privacy.md`; never claim historical removal from a
normal file-edit commit.
