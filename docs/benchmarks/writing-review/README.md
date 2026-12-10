# The harnesses of the review of writing speed (PERF-339)

Kept as the reviewer wrote them. [The report](../../research/writing-speed-2026-12.md) says what each gives and its limits. Run the Python programs from the repository's root; they read the ring's records under `docs/benchmarks/`.
`ring_sim.py` (a discrete-event model of the 16 nodes) with `fit.py`, `scenarios.py`, `multidraft.py`, `split_rings.py`, `hybrid.py`, `radix.py`, `outside.py`, `combo.py`, `exchange_cpu.py`, `longctx.py`, `depth.py`: **models, not measurements**.
`copydraft.py` (output `copydraft.txt`): a simulation of drafts copied from the context; it needs the model's tokenizer file, which is not committed.
`add_bench.rs`: the two addition loops of a step of a sum. `split-probe/` (`cargo run --release` there; raw `split-probe*.txt`): split against whole attention on one node, computing only.

Not the reviewer's, added with [PERF-343](../performance-index.md) once copy drafts were built: `copybuilt.py` (the built rule on the same texts; outputs `copybuilt-model.txt` and `copybuilt-measured.txt`, the latter with the round ratios of `copycosts.json`): **a simulation**.
`copybackoff.py` (output `copybackoff.txt`), added with [PERF-345](../performance-index.md): a **replay** of the copy rule, without and with brakes on copies that keep missing, on the tokens the model wrote on the ring and on texts made up to miss; modelled speeds.
`copyrules346.py` (output `copyrules346.txt`), added with [PERF-346](../performance-index.md): a **replay** of other rules for copying on the tokens of the ring of PERF-346 and PERF-344 and on texts made to miss; modelled speeds, none built.
