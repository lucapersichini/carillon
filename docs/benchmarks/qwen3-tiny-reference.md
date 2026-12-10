# The engine reproduces the Hugging Face Qwen3 MoE implementation on tiny random models: the logits agree to 6.2e-05, the same experts are chosen in all 356 routes, and the top choice is the same at all 172 positions

2026-11-05, step 2 of [ADR 0098](../adr/0098-a-qwen3-moe-model-what-is-built-and-tested.md). A correctness result, not a measurement of speed: nothing here goes into the [performance index](performance-index.md). Machine-readable summary: [qwen3-tiny-reference-results.json](qwen3-tiny-reference-results.json).

## What was run

`benchmarks/qwen3-tiny-oracle.py` builds a Qwen3 mixture-of-experts model with random weights (`torch` 2.15.0 CPU, `transformers` 5.22.1), rounds every weight to BF16 as a published checkpoint is, and writes it **in the layout Qwen publishes**: one safetensors file, `model.layers.N.self_attn.{q,k,v,o}_proj.weight`, `self_attn.{q,k}_norm.weight` of one head's width, `mlp.gate.weight` for the router and one tensor a matrix for every expert (`mlp.experts.J.{gate,up,down}_proj.weight`). It then loads that file back **with the library** (`Qwen3MoeForCausalLM.from_pretrained`, float32, eager attention), which turns the per-expert tensors into its own fused ones, and checks that it read every tensor as the bytes say (the gate and the up matrix in the order the layout names them). That model is the reference: the logits of every position and the experts each token chose in each layer.

`crates/mesh-model/examples/compare-qwen3-tiny.rs` runs **the same file through the engine**: the embedding, every layer (grouped attention with a head of its own width, the query and key norms per head, rotary embedding with a base of 1,000,000, routing with the selected weights normalized), the final norm and the head, as one prefill of the whole sequence and then token by token through a cached session. Seven runs, each a model of 2 or 3 layers, hidden size 64, vocabulary 128 (the variants change what the base one does not cover):

| Variant | What it covers | Heads (query/key x width) | Experts / top-k | Layers | Positions |
|---|---|---|---|---:|---:|
| `base` (seeds 7, 11, 23) | the geometry of Qwen3-30B-A3B in small: a query matrix (128 rows) twice the hidden size, grouped heads, norms per head, `norm_topk_prob` | 8 x 16 / 2 x 16 | 8 / 2 | 2 | 12 |
| `full_softmax` | the other normalization of the selected weights (OLMoE's) | as `base` | 8 / 2 | 2 | 12 |
| `narrow_heads` | a query matrix narrower than the hidden size, as many key heads as query heads | 4 x 8 / 4 x 8 | 8 / 2 | 2 | 12 |
| `many_experts` | more experts, a larger top-k, a third layer | as `base` | 16 / 4 | 3 | 12 |
| `long` | a longer sequence (positions up to 99) | as `base` | 8 / 2 | 2 | 100 |

## Result

| Run | Largest difference in a logit | Routes equal | Top choice | Cached steps against the prefill |
|---|---:|---:|---:|---:|
| base (seed 7) | 7.6e-06 (the largest logit is 9.0) | 24 / 24 | 12 / 12 | identical bits |
| base (seed 11) | 6.2e-05 (the largest logit is 8.9) | 24 / 24 | 12 / 12 | identical bits |
| base (seed 23) | 9.4e-06 (the largest logit is 9.0) | 24 / 24 | 12 / 12 | identical bits |
| full_softmax (seed 7) | 8.3e-06 (the largest logit is 8.9) | 24 / 24 | 12 / 12 | identical bits |
| narrow_heads (seed 7) | 1.2e-05 (the largest logit is 7.9) | 24 / 24 | 12 / 12 | identical bits |
| many_experts (seed 7) | 1.6e-05 (the largest logit is 8.9) | 36 / 36 | 12 / 12 | identical bits |
| long (seed 7) | 2.5e-05 (the largest logit is 9.0) | 200 / 200 | 100 / 100 | identical bits |

**Against the prediction written first (ADR 0098):** the logits agree to 2e-3 at every position and entry: predicted 80%, **met with a margin of 30** (the worst is 6.2e-05); beyond 1e-2: predicted 5%, not seen; the top choice the same at every position: predicted 95%, **met** (no position had two best logits within 1e-3, so none was left out); the routes the same: predicted 97%, **met** (356 of 356). By the rule, the geometry is right and step 3 (real tensors of the first layers) follows.

## The same models through the converter and the native loader (ADR 0098 step 4)

The tiny models were also converted and opened the way a campaign does it. `benchmarks/qwen3-converted-model-check.py` writes each model with the oracle, converts it with `full_checkpoint.prepare.build` (a spec read from its config; the manifest has schema `mesh-full-v2` and carries the description of the model), and the `compare-converted-model` example of mesh-peer opens the converted directory with the loader that `resident-user` and `resident-generate` use (`cloud_support/model.rs`, with `MESH_MOE_TEST_MODEL=1` because a test model is not pinned): the embeddings, the layers (attention with its own head width, norms per head, selected or full softmax), the head in BF16 words, the catalog's experts with the F32 reference kernel, as one prefill and then token by token.

| Variant | Layers x experts, top-k | Query / key rows | Positions | Largest difference in a logit | Top choice | Cached steps against the prefill |
|---|---|---|---:|---:|---:|---|
| base | 2 x 8, 2 | 128 / 32 | 12 | 1.0e-05 | 12 / 12 | identical bits |
| full_softmax | 2 x 8, 2 | 128 / 32 | 12 | 8.7e-06 | 12 / 12 | identical bits |
| narrow_heads | 2 x 8, 2 | 32 / 32 | 12 | 1.7e-05 | 12 / 12 | identical bits |
| many_experts | 3 x 16, 4 | 128 / 32 | 12 | 1.2e-05 | 12 / 12 | identical bits |
| long | 2 x 8, 2 | 128 / 32 | 100 | 4.0e-05 | 100 / 100 | identical bits |

**4.0e-05 at worst**, the same top choice at all 148 positions, and the cached steps give the bits of the prefill. This check had no prediction written for it before it ran; it uses the threshold of step 2 (2e-3), which it meets by a factor of about 50. It settles that the converter writes what the loader reads for the shapes of Qwen3 (a query matrix wider than the hidden size, norms of a head's width, `selected-softmax` in the catalog), and nothing about the resident ring, the cloud job or the real model's sizes.

## What it settles, and what it does not

- The conventions of Qwen3 that the engine could have had wrong are the reference's: the rotary embedding is the split-half one with the base from the config, the query and key norms are applied to each head before it, each query head reads the key and value head of its group, the selected weights are normalized (`norm_topk_prob`) or not as the config says, the output matrix reads the query width back to the hidden size.
- A cached session gives exactly the bits of the whole-sequence prefill.
- **Not settled:** these are random weights of a tiny model, not trained ones (the values the real model produces, their scale and their spread, are not those); the sizes of the real model (hidden size 2048, 48 layers, 128 experts, vocabulary 151,936) are not exercised; the differences are those of float32 arithmetic in another order, and BF16 matters only through the rounding of the weights, which both sides read alike. One library version. The real tensors of the first layers of Qwen3-30B-A3B are step 3.

## Reproduce

Needs `torch` and `transformers` in an ignored local environment (they are not dependencies of the repository). Windows or Linux:

```
python benchmarks/qwen3-tiny-oracle.py --output OUT --seed 7 --variant base
cargo run -p mesh-model --example compare-qwen3-tiny -- OUT
```
