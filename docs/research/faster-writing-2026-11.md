# Writing faster at 1 Gbit/s: what recent work offers (read 2026-11-30)

Question: a token written by the ring costs about 27 ms (16 network, 11 computing) and each token needs the one
before. What do recent papers and releases offer for this ring (16 CPU PCs, ordinary Ethernet)? Numbers below are
the authors' own, on GPUs unless said otherwise; none was measured on CPUs over Ethernet. Local figures are in
[PERF-278 and PERF-279](../benchmarks/performance-index.md).

## The model's own draft head (MTP): the lead worth following

- `config.json` of Qwen3.6-35B-A3B declares `mtp_num_hidden_layers: 1` (read locally). The published checkpoint's index
  lists `mtp.*` tensors in its last two shards, and the [model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) gives
  launch commands with it (weights not downloaded here).
- Shape, from [vLLM's implementation](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py):
  the next token's embedding and the main model's last hidden state, a projection of both back to 2,048, one
  full-attention layer with its experts, a norm; the embedding table and output head are the model's. One layer, used
  again for each further drafted token.
- Published acceptance with 3 drafted tokens: [3.1 to 3.6 tokens per verification](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash)
  on math, code and chat sets (BF16, greedy); [78 percent of drafted tokens with 2](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090)
  (4-bit, llama.cpp). **With this ring's approximations (8-bit cache, integer kernels, rounded sums) it is not known.**

## Drafting from the text already there (retrieval)

[AgSpec](https://arxiv.org/html/2610.01108) (coding agents): drafts from the session and the opened files, also in
their diff form; the number drafted follows the length of the match and is tuned as it goes. This repository's engine
has the simplest form (one token from the last match).

## Taking back rejected tokens in a recurrent (Gated DeltaNet) state

[SpecLA](https://arxiv.org/html/2607.16673), [TreeWY](https://arxiv.org/html/2608.20961v1),
[HybridSpec](https://arxiv.org/html/2611.04055): keep each drafted token's small factors, not a copy of the state, and
rebuild the state of the accepted ones. HybridSpec also chooses how many drafted tokens to verify in each round from
their cost and chance, which is what this project's rule (the program decides) asks.

## Separate draft models

DFlash drafters for this model have [about 0.4 billion parameters](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash);
on one PC's two compute threads that is far more work than the ring saves (derived, not tried). A llama.cpp test found a
[0.8-billion draft model slower than none](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090).

## The network itself

[SiFAR](https://arxiv.org/abs/2607.08973) and [NVRAR](https://arxiv.org/abs/2511.09557) shorten the same small
all-reduces but need GPU switches or HPC interconnects: not usable here. Nothing found that makes fewer or cheaper
sums per token over ordinary Ethernet on CPUs. Seen in a search and not read:
[Echo](https://arxiv.org/pdf/2610.14277) (error-compensated 4-bit communication).

## What this means for the ring (derived)

Every token, drafted or not, has to be computed: reading several tokens in one pass saves no computing on a node
(PERF-279), so a further position costs about 10 ms (9.5 measured on the ring with two, PERF-263). Drafting removes
waiting, not work: the ceiling is about 100 tokens a second with perfect, free drafts. With the MTP head's published
acceptance scaled down a little, and 2 to 4 ms to draft a token, the estimate is 43 to 53 tokens a second against 37,
on any text. The earlier attempt with another model's draft layer measured [+11 percent](../benchmarks/performance-index.md)
(PERF-225): its drafts were right, but each cost 14 ms.

**Measured since** ([PERF-282](../benchmarks/performance-index.md), real weights): the head's first draft right 88 percent with this ring's approximations, 3.09 tokens a verification with 3 drafts.

## 2026-12-01: after the ring run (PERF-284)

Read to see whether the small gain is ours or the method's. Nothing found measures a CPU ring over ordinary Ethernet.

- [The Frontier Lab, "MTP defaults are a trap"](https://thefrontierlab.ai/mtp-defaults-are-a-trap/) (2026-05-28; Qwen3.6-35B-A3B, llama.cpp, one integrated GPU with unified memory): generation +11 percent with 1 draft, +10 with 2, about 0 with 3, -14 with 4, -59 with 8. The author suggests, without measuring it, that each verified token routes to its own experts, so their weights are not shared.
- [NVIDIA, ReplaySSM](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/) (GPUs, large batches): a state snapshot after every draft token is costly there; keeping the inputs in a buffer and committing only the accepted ones is faster. At batch size 1 they report no speedup from it.
- A preprint on speculation in decentralized inference ([arXiv 2511.11733](https://arxiv.org/abs/2511.11733)) was found; its text could not be read, so nothing is taken from it.

## 2026-12-01 evening: two ideas on paper (nothing measured for the second)

**The drafted rows' sums in flight together** ([PERF-291](../benchmarks/performance-index.md)): the largest margin seen for the head, by calculation about 52 to at most 68 tokens a second at 1 Gbit/s; the code exists and was slower on the ring, why is NOT established (checking in PERF-291).

**Vector quantization / a codebook for the exchanged sums** (the owner's question; never evaluated before): a sum is a dense continuous vector of 2,048 values, different at every token and layer, so an index into a shared table can only be a lossy nearest-entry. From rate-distortion theory each bit less a value costs about 6 dB, and vector quantization gains at most about a quarter of a bit over a scalar quantizer at equal error; the 5 bits a value we send (4-bit integers with a scale every 16) are already at the edge of the quality rule (the 4-bit floating formats fell outside it, [PERF-264](../benchmarks/performance-index.md)). Encoding against a 65,536-entry codebook costs about 130 million operations a vector, milliseconds, against a sum that takes 0.17 ms. The time of an exchange follows its packets, not its bytes, and a row already fills one packet; the byte-proportional part is about 72 of about 170 us a sum at 1 Gbit/s, so 20 percent fewer bytes would give about 1 of 21.6 ms a token, less than a transform to make the vectors codeable would cost. The only place bytes matter is the drafted rows (two rows would share a packet below about 700 bytes a row), which needs about 2.5 bits a value. Published work found: block-scalar 4-bit communication with the outliers kept in full precision ([Dong et al.](https://arxiv.org/html/2411.07942v1), about 4.2 bits on average), [Flash Communication](https://arxiv.org/html/2412.04964v2), [Echo](https://arxiv.org/pdf/2610.14277) (error compensation); vector quantization at 2 bits only for weights and caches ([VPTQ](https://arxiv.org/pdf/2409.17066v2.pdf), [QTIP](https://arxiv.org/pdf/2406.11235v2), [VQ-LLM](https://arxiv.org/html/2503.02236v2)), none for the sums between nodes (a quick search, the papers read only through summaries). **Not measured; not recommended now.**
