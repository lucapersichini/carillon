# One machine against the ring: the measuring harness ([PERF-401](../performance-index.md))

The same model (Qwen3.6-35B-A3B), the same prompts and the same eight quality texts as the ring's rows, run on **one machine** with
[llama.cpp](https://github.com/ggml-org/llama.cpp) (and, on the large machine, [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)), so
that the ring's figures can be set beside a single computer's. Results and their limits are in
[PERF-401](../performance-index.md); the raw files are [8 vCPU](../qwen36-llama-small.json) and [64 vCPU](../qwen36-llama-big.json).

- [`llama_measure.py`](llama_measure.py) runs on the measured machine. It starts `llama-server` (one slot, or eight for the users rows), sends
  the prompts as token ids with `temperature 0`, `top_k 1`, no prompt cache, and records the server's own timings (tokens read and written, milliseconds,
  drafted and accepted tokens). Rows, in order: tokenizer check, quality (`llama-mesh-nll`, below), `llama-bench` sweep over threads, draft-setting
  sweep on calibration prompts, then **one user with drafts on** (the chat of 128 tokens three times, reads of 4,000 and 16,000 tokens each followed by 128
  tokens written, then up to 20 coding tasks of 1,024 tokens), **8 users** (128 tokens each, twice), one user and 8 users **with drafts off**, and the
  other draft type. A step starts only if its expected time fits the time left, and a row that does not run is listed under `not_run`: the small
  machine's long reads did not run for that reason.
- [`llama_parse.py`](llama_parse.py) turns the programs' output into numbers (server log lines, `llama-bench` rows, statistics).
- [`llama_nll.cpp`](llama_nll.cpp) is `llama-mesh-nll`, 173 lines of C++ added to the llama.cpp tree: one forward pass over the 384 ids of a text, the
  negative log-likelihood of each next token in f64, the mean over 383 positions. The ring's own score (`qwen-quality-check`) uses the same texts and the
  same ids, so the two are on the same footing.

**Pinned:** llama.cpp tag v1.1.1 (commit `1579b02545274244eb159d204218d8dfab37baf0`), ik_llama.cpp commit `0af42f7cc83f972509574e6181d223cc08c5d83e` (needs
`#include <cstddef>` in `src/unicode-data.h` to compile with gcc-12), both built static with `-march=znver4`. Weights: the official files of
`ggml-org/Qwen3.6-35B-A3B-GGUF` at revision `52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a` (Q4_K_M 20.5 GB, Q8_0 36.9 GB; draft files `mtp-` and `dflash-`).

**Limits of the runs** (`limits` in the raw files): `bench_reps 2`, `tg_tokens 64`, `pp_tokens 512`, `ctx_single 20480`, `ctx_users 8192`,
`calibration_tokens 192`, `coding_prompts 20` of `coding_tokens 1024`, `chat_tokens 128`, `read_sizes [4000, 16000]` twice each, `users_reps 2`,
`users_tokens 128`; ik_llama.cpp: 6 coding tasks, one repetition, drafts off for 8 users (the library refuses draft decoding with several slots).

The launch plumbing (renting the machines, staging the files, collecting the results) is not part of this repository.
