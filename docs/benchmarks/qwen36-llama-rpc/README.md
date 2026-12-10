# llama.cpp's RPC backend on the ring's 16 machines: the measuring harness ([PERF-404](../performance-index.md))

The same model (Qwen3.6-35B-A3B), the same prompts and the same 1 Gbit/s link as the ring's rows, with the model split across the same 16 machines by
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s own RPC backend, so that the ring's figures can be set beside llama.cpp's way of using several
machines. Results and their limits are in [PERF-404](../performance-index.md); the raw file is [qwen36-llama-rpc16.json](../qwen36-llama-rpc16.json).

- [`rpc_measure.py`](rpc_measure.py) runs on the head machine and reuses [`llama_measure.py`](../qwen36-llama-compare/llama_measure.py) and
  [`llama_parse.py`](../qwen36-llama-compare/llama_parse.py) of the one-machine harness (copy the files next to each other to run it). It starts
  `llama-server --rpc <the workers> -ngl 38` and runs: one user with drafts off (the chat of 128 tokens three times, four coding prompts of 256 tokens, reads of
  4,000 and 16,000 tokens each followed by 128 written), 8 users with drafts off, then one user with the model's own MTP head drafting 3 tokens.
- [`rpc_jobs.py`](rpc_jobs.py) is what a machine runs: the link shaping (`tc tbf` at 1,000 Mbit/s, MTU 1,500), a TCP link test, `ggml-rpc-server` as a detached unit
  (4 threads, `-c` cache), and the measurement unit. [`rpc_plan.py`](rpc_plan.py) and [`rpc_config.py`](rpc_config.py) hold the numbers and the specs.
- [`rpc_repro.sh`](rpc_repro.sh) starts N loopback RPC servers and one head on a tiny random Qwen3.6-shaped model: **with 16 servers the head aborts, with 15 it works**
  (llama.cpp 1.1.1, commit `1579b02`). That is why the measured layout is 15 workers (nodes 1 to 15) and a head (node 0) that keeps layers 0 to 2.

**Build:** the same static Zen 4 build as [the one-machine harness](../qwen36-llama-compare/README.md) with `-DGGML_RPC=ON -DGGML_RPC_RDMA=OFF` (a static link fails on libibverbs) and the target `ggml-rpc-server`.

The launch plumbing (renting the machines, staging the files, collecting the results) is not part of this repository.
