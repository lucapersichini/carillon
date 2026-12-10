# A conversation kept open on the ring

> **Scope.** This folder keeps the experiment's own scenario makers, summarizers and scorers. The launch, staging and readiness scripts that provisioned the rented machines are not published; the README still names them where it describes what was run.

Built 2026-11-27 on the owner's go, for a coding agent of their own: the ring keeps what it has read, so a turn reads only what is added, and a point can be saved and gone back to (the saved start of instructions and tools; a try undone). Without it the ring reads the whole history at every turn.

- Engine: `crates/mesh-engine/src/nemotron_ring/conversation.rs` (`Conversation`, `RingSnapshot`, the commands node 0 hands to every node over the ring).
- Node: `nemotron-ring-node --converse 127.0.0.1:7311` on every node (the product's wire and integer stack); node 0 takes one JSON request a line, one connection at a time:
  `{"append": [ids], "max_new": 400, "stop": [11]}` (answered by a `{"token": id}` a line and a `{"done": true, ...}`), `{"read": [ids]}`, `{"mark": true}`, `{"back": k}`, `{"reset": true}`, `{"quit": true}`.
  **The requests are not authenticated:** keep the address on the loopback of node 0's PC.
- `talk.py TOKENIZER_JSON`: type to the model; only the new text is sent.
- `rehearse_conversation.py NODE_EXE BUNDLES WORK`: sixteen processes on one PC with stand-in bundles.

## The multi-step agent check on the real model (run 2026-11-27)

5 of 6 tasks passed; a step takes about 2 s of the ring; generation 45 tokens a second on the cloud's network, lower than expected and not explained ([PERF-246](../performance-index.md), [transcript](../nemotron-nano-agent-transcript.json)). A first launch the same day failed before any request: the ring did not start (on Linux, a node that started a few seconds after its partner ended the partner's link); fixed in `udp_link.rs` ([PERF-245](../performance-index.md)).

- `agent.py`: six small tasks in made-up repositories (find a port, rename across files, change a constant, add a field, fix a failing test, find where a helper is used), five tools answered from dictionaries of text: **nothing is executed**, the test run's outcome is worked out by reading the files, every task is graded by reading them. The instructions and tools are read once, saved, and every task starts from there. Before them, the three programming tasks the one-shot check left unfinished (`cloud-kit-nemotron-quality`), with twice the budget. At most 12 steps a task, 2,048 tokens a step.
- Cloud: the node jobs `converse-start` and `converse-ask` (a request is put in the stack's bucket, sent to node 0 on its own loopback, the answer returned as the job's output: at most 2,500 tokens a request). The launcher is the kit's `run_converse.py` (made from the ring launcher, in `.local-lab`).
- `rehearse_cloud_path.py`: the node jobs and the agent on 16 local processes with stand-in bundles (passed 2026-11-27; the launcher's new steps were also run with the cloud simulated). The times of a step through the cloud include the job's delay: the ring's own `first_ms` and `ms` are the model's.

**Checked:** on the tiny model (1, 2 and 4 nodes; the 4-byte wire, and the 8-bit wire with the integer stack): text added in turns gives the tokens of the whole text read at once, writing on after a turn is writing longer, a stop token ends a turn, going back to a saved point gives what followed it; commands reach 1 to 8 nodes whole.

**Not done:** one run on the real model, none with 1 Gbit/s emulated or with long conversations; one conversation at a time, one user; no authentication; nothing is kept when a node ends; the model's earlier reasoning stays in the conversation (its template would drop it, which would mean reading the history again).
