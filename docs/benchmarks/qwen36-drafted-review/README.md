# Review of the drafts for several writers (PERF-340, PERF-341), before the ring run of PERF-342

An independent review's evidence ([PERF-342](../performance-index.md)). Patches are against commit fff1c54 and are NOT applied; the batched draft heads it prototyped are in the code.

| file | what |
|---|---|
| random-operations-test.rs, .txt | random operations on several conversations of one ring, each compared with the same alone without drafts; as run on PERF-342's code (two settings added) |
| join_recheck.py, .txt | the joining text of PERF-340's ring run read again: its rates only while both writers still wrote (assumes pieces of 32 rows) |
| lane-pools.patch, lane-pools-windows.txt, lane-pools-linux.txt | tried, not built: a pool of the linear layers' copies for each lane (A: as before with counters; B: pools) |
| rows-in-turn.patch, rows-in-turn.txt, sim_lanes_order.py, .txt | tried, not built: a drafted pass's rows laid out in turn by conversation; a model of it, and a measurement that did not confirm the model |
