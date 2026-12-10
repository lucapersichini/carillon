"""Development-only oracle for the Qwen3 mixture-of-experts adapter (ADR 0098, step 2): a tiny model with random weights.

Writes a checkpoint in the layout Qwen publishes (one safetensors file, BF16, one tensor per matrix of every expert, `mlp.gate.weight` for the
router, `self_attn.{q,k}_norm.weight` of one head's width) and a config.json, loads it back with the Hugging Face `transformers`
implementation (`Qwen3MoeForCausalLM`, float32, eager attention), checks that the library read the bytes as the layout says, and records
the logits of every position and the experts each token chose in each layer. `compare-qwen3-tiny` (crates/mesh-model/examples) runs the
same file through the engine and compares.

Needs `torch` and `transformers` (not a dependency of the repository; install them in an ignored local environment). No download, no network.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

SHAPE = dict(
    vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2,
    head_dim=16, max_position_embeddings=64, rms_norm_eps=1e-6, tie_word_embeddings=False, num_experts=8, num_experts_per_tok=2,
    moe_intermediate_size=32, norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[], rope_parameters={"rope_theta": 1000000.0, "rope_type": "default"},
)


# Other shapes of the same family, each changing what the base one does not cover: the other normalization of the selected weights (OLMoE's),
# a head narrower than the hidden size over the heads with as many key heads as query heads, more experts and a larger top-k, a longer sequence.
VARIANTS = dict(
    base={},
    full_softmax=dict(norm_topk_prob=False),
    narrow_heads=dict(num_attention_heads=4, num_key_value_heads=4, head_dim=8),
    many_experts=dict(num_experts=16, num_experts_per_tok=4, num_hidden_layers=3),
    long=dict(max_position_embeddings=128),
)


def build(seed, shape):
    """A model whose weights are random, rounded to BF16 as a published checkpoint is, with norms near one."""
    torch.manual_seed(seed)
    model = Qwen3MoeForCausalLM(Qwen3MoeConfig(**shape))
    std = dict(embed_tokens=1.0, q_proj=0.25, k_proj=0.25, v_proj=0.25, o_proj=0.25, gate_up_proj=0.25, down_proj=0.25, gate=0.6, lm_head=0.3)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                key = next(k for k in std if k in name)
                p.copy_(std[key] * torch.randn_like(p))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
    return model


def published_layout(model, shape):
    """The tensors of the model under the names and shapes of Qwen/Qwen3-30B-A3B: gate_proj, up_proj and down_proj of each expert apart."""
    inner = shape["moe_intermediate_size"]
    tensors = {}
    for name, p in model.named_parameters():
        if "mlp.experts.gate_up_proj" in name:
            prefix = name.removesuffix("gate_up_proj")
            for e in range(shape["num_experts"]):
                tensors[f"{prefix}{e}.gate_proj.weight"] = p[e, :inner].detach().to(torch.bfloat16).contiguous()
                tensors[f"{prefix}{e}.up_proj.weight"] = p[e, inner:].detach().to(torch.bfloat16).contiguous()
        elif "mlp.experts.down_proj" in name:
            prefix = name.removesuffix("down_proj")
            for e in range(shape["num_experts"]):
                tensors[f"{prefix}{e}.down_proj.weight"] = p[e].detach().to(torch.bfloat16).contiguous()
        else:
            tensors[name] = p.detach().to(torch.bfloat16).contiguous()
    return tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="base")
    args = parser.parse_args()
    shape = {**SHAPE, **VARIANTS[args.variant]}
    if args.variant == "long":
        args.tokens = max(args.tokens, 100)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    model = build(args.seed, shape)
    reference_weights = {k: v.clone() for k, v in model.state_dict().items()}
    Qwen3MoeConfig(**shape).save_pretrained(out)
    save_file(published_layout(model, shape), str(out / "model.safetensors"), metadata={"format": "pt"})
    # The library reads the published layout itself (per-expert tensors into its fused ones): this is the reference.
    loaded = Qwen3MoeForCausalLM.from_pretrained(out, dtype=torch.float32, attn_implementation="eager").eval()
    for name, value in loaded.state_dict().items():
        if not torch.equal(value, reference_weights[name]):
            raise SystemExit(f"the library read {name} differently from the bytes written")
    generator = torch.Generator().manual_seed(args.seed + 1)
    tokens = torch.randint(0, shape["vocab_size"], (1, args.tokens), generator=generator)
    routes = [[] for _ in loaded.model.layers]
    hooks = [layer.mlp.gate.register_forward_hook(lambda m, i, o, k=k: routes[k].append(o[2].detach().clone())) for k, layer in enumerate(loaded.model.layers)]
    with torch.no_grad():
        logits = loaded(tokens).logits[0]
    for h in hooks:
        h.remove()
    # routes[layer] holds the one call of the router: the experts chosen for each position, in ascending order.
    chosen = [[sorted(row) for row in r[0].tolist()] for r in routes]
    digest = hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest()
    import transformers
    (out / "reference.json").write_text(json.dumps(dict(
        schema="qwen3-tiny-oracle-v1", seed=args.seed, tokens=tokens[0].tolist(), logits=logits.tolist(), routes=chosen,
        model_sha256=digest, torch=torch.__version__, transformers=transformers.__version__, shape=shape, variant=args.variant)))
    margins = logits.sort(dim=-1, descending=True).values
    print(json.dumps(dict(positions=len(tokens[0]), vocabulary=logits.shape[-1], top_two_margin_min=float((margins[:, 0] - margins[:, 1]).min()),
                          logit_abs_max=float(logits.abs().max()), model_sha256=digest)))


if __name__ == "__main__":
    main()
