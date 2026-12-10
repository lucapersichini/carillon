# Layer 0 of the real Qwen3-30B-A3B runs through the engine with the output of the Hugging Face layer to 9.3e-07 of its largest value, the same 8 experts chosen for each of 12 tokens, from 475 MB read of the 61 GB

2026-11-05, step 3 of [ADR 0098](../adr/0098-a-qwen3-moe-model-what-is-built-and-tested.md). A correctness result, not a measurement of speed. Machine-readable summary and the ledger of every byte range read: [qwen3-layer0-reference-results.json](qwen3-layer0-reference-results.json).

## What was run

`benchmarks/qwen3-layer-oracle.py` read from Hugging Face, **by byte range and at the pinned revision** `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` of `Qwen/Qwen3-30B-A3B` (Apache-2.0), only what layer 0 needs for the 12 tokens of one real sentence ("The capital of France is Paris. The capital of Italy is", tokenized with the `tokenizer.json` of that revision): the config, the tokenizer, the header of the first shard, the 12 embedding rows of the tokens (4 KB each), the attention matrices (query 4096 x 2048, key and value 512 x 2048, output 2048 x 4096), the four norms and the router of layer 0 (38 MB), and **the 45 experts that the router of layer 0 chose for these tokens** (found first with the reference and the router alone, then read, 9.4 MB each). That is 160 requests and **474.6 MB in 445 seconds** of the 61,064,245,248 bytes of the model (the owner approved the download: layer 0 only, about 0.5 GB). Hugging Face gives no digest for a byte range: the trust is in the pinned revision and TLS, and the SHA-256 of every range is in the ledger. This is a development check, not a loader.

**An exception to the roadmap's rule:** real checkpoint downloads and execution stay cloud-only under the test authorization, with local verification on synthetic fixtures. The owner approved this one download and local run in chat (layer 0 only); it is recorded in the [roadmap](../roadmap.md) and is not a general permission. The files are in ignored local storage.

The reference is the `transformers` 5.22.1 decoder layer (float32, eager attention, `torch` 2.15.0+cpu) on those tensors; the experts not read are zero and are never chosen. `compare-qwen3-layer` runs the same files through the engine's `DecoderLayer` (the F32 reference kernels; the 4/5 copy is not involved): grouped attention of 32 query heads and 4 key/value heads of 128 over a hidden size of 2048, the query and key norms per head, rotary embedding with a base of 1,000,000, the router with the selected weights normalized, the 45 experts. A file that is not the one the oracle wrote is refused by its digest; an expert the router chose and the oracle did not read is an error.

## Result

| | |
|---|---|
| Tokens, hidden size | 12, 2048 (the output of layer 0 is 12 x 2048 values) |
| Largest absolute value of the reference output | 2.5613 |
| **Largest difference between the engine and the reference** | **2.38e-06** (at token 0, coordinate 1992), **9.3e-07 of the largest value** |
| Experts chosen, the 8 of each token | **equal for 12 of 12 tokens** |
| Smallest gap between the 8th and the 9th probability of the router | 7.0e-05 (no near tie) |
| Non-finite values | none |
| Distinct experts for 12 tokens | 45 of 128 |

**Against the prediction written first (ADR 0098):** the experts to read, 35 to 70 (my estimate 45): **45**; the download, 0.37 to 0.72 GB: **0.475 GB**; the difference at most 1e-4 of the largest value (85%): **met, by a factor of about 100**; at most 1e-3 (97%): met; the same 8 experts for each token (93%): **met**; no non-finite value (99%): met. By the rule, the conventions hold on trained values and step 4 follows.

## What it settles, and what it does not

- The geometry that step 1 added (a head of 128 over a hidden size of 2048 with 32 heads, norms per head, selected weights) works on the real tensors: the scale and the spread of trained values, a 4096 x 2048 query matrix, 128 experts of which 45 were used.
- **Not settled:** one layer (the first; the later layers have larger activations and the real model has 47 more), a sentence of 12 tokens (positions up to 11; the rotary base of 1,000,000 matters more at long positions), the F32 reference kernels (the BF16 split layout and the 4/5 copy are the engine's, not exercised here), the layer's output only (not the logits of a whole forward pass), and one library version. The whole model against a reference needs a machine with the memory for 61 GB and is not planned without asking the owner.
