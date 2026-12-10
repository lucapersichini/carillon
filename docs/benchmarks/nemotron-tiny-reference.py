"""A TINY RANDOM Nemotron-H model and the reference outputs of the model's OWN code (the real `modeling_nemotron_h.py` of the pinned revision, on a CPU, in float32), to check the Rust adapter against.

The Rust adapter (`mesh-model::nemotron`) must give what the real code gives: the same hidden state after the embeddings, after every block and after the final norm, the same expert choices of every MoE layer, the same logits and the same greedy tokens. This script writes, in OUT_DIR:
  config.json            the real config of the model with the sizes cut down (every other field kept), the pattern `MEM*EMEM` (Mamba-2, MoE, Mamba-2, attention, MoE, Mamba-2, MoE, Mamba-2)
  model.safetensors      the random weights in the names and the layout of the real checkpoint (`backbone.layers.N.mixer...`), the matrices as BF16, the small tensors as F32 (the Rust loader reads any dtype)
  reference.safetensors  `ids` (the input tokens), `emb`, `h.N` (the hidden state after block N), `final` (after the final norm), `logits`, `route.N` (the experts chosen at each position by MoE layer N, in the order of the router) and `greedy` (the tokens
                         a greedy continuation of the last IDS_TOKENS tokens produces, from full forward passes without a cache, the path the census uses)
The values of the weights are rounded to BF16 and then read back as float32, so the model's float32 arithmetic works on exactly the numbers the Rust code reads.

Usage: python -I nemotron-tiny-reference.py REAL_FILES_DIR OUT_DIR
  REAL_FILES_DIR holds the real `config.json`, `configuration_nemotron_h.py` and `modeling_nemotron_h.py` (revision bf77c3174f68ad409e1c2aa60daeb46e32d1c606 of the BF16 checkpoint); needs torch (CPU), transformers 4.55.4, safetensors, einops.
"""
import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TOKENS = 40  # longer than the chunk (16) and not a multiple of it: the model's chunked scan runs on three chunks with padding
GREEDY = 6


def main():
    real, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for var, value in dict(HF_HOME=out / ".hf", HF_MODULES_CACHE=out / ".hf-modules", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false").items():
        os.environ[var] = str(value)
    sys.path.insert(0, str(REPO / "cloud-pilot/full_checkpoint"))
    import census
    import torch
    from safetensors.torch import save_file

    config = json.loads((real / "config.json").read_text())
    config.update(
        hidden_size=64, head_dim=16, num_attention_heads=4, num_key_value_heads=2, mamba_num_heads=8, mamba_head_dim=16, ssm_state_size=16, n_groups=2, chunk_size=16,
        n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=32, moe_shared_expert_intermediate_size=48, intermediate_size=32, num_hidden_layers=8,
        hybrid_override_pattern="MEM*EMEM", vocab_size=128, max_position_embeddings=4096, bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    code = out / "code"
    code.mkdir(exist_ok=True)
    shutil.copy(out / "config.json", code / "config.json")
    for name in ("configuration_nemotron_h.py", "modeling_nemotron_h.py"):
        shutil.copy(real / name, code / name)
    census.cpu_compat(torch)
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(str(code), trust_remote_code=True, local_files_only=True)
    torch.manual_seed(11)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32).eval()
    gen = torch.Generator().manual_seed(12)

    def randn(*shape):
        return torch.randn(*shape, generator=gen)

    keep_f32 = ("gate.weight", "gate.e_score_correction_bias", "A_log", "D", "dt_bias", "conv1d.bias")
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.log(1 + 15 * torch.rand(p.shape, generator=gen)))
            elif name.endswith(".D"):
                p.copy_(randn(*p.shape))
            elif name.endswith("dt_bias"):
                p.copy_(0.5 * randn(*p.shape))
            elif "conv1d.weight" in name:
                p.copy_(0.4 * randn(*p.shape))
            elif "conv1d.bias" in name:
                p.copy_(0.1 * randn(*p.shape))
            elif name.endswith("norm.weight") or name.endswith("norm_f.weight"):
                p.copy_(1 + 0.15 * randn(*p.shape))
            elif name.endswith("gate.weight"):
                p.copy_(0.6 * randn(*p.shape))
            elif name == "backbone.embeddings.weight":
                p.copy_(0.7 * randn(*p.shape))
            else:  # the matrices: one over the square root of the inputs keeps the activations of order one
                p.copy_(randn(*p.shape) / p.shape[-1] ** 0.5)
            if not name.endswith(keep_f32):
                p.copy_(p.bfloat16().float())
        for name, b in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                b.copy_(0.1 * randn(*b.shape))
    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    # the matrices and the norm scales are stored as BF16 (their values are already BF16-rounded); the router's weights, the small state-space tensors and the convolution's taps stay float32
    saved = {}
    for k, v in state.items():
        as_bf16 = k.endswith("norm.weight") or k.endswith("norm_f.weight") or (v.ndim == 2 and not k.endswith("gate.weight"))
        saved[k] = v.bfloat16() if as_bf16 else v.float()
    save_file(saved, str(out / "model.safetensors"))

    ids = torch.randint(3, cfg.vocab_size, (1, TOKENS), generator=gen)
    captured, routes = {}, {}
    handles = [model.backbone.embeddings.register_forward_hook(lambda m, a, o: captured.__setitem__("emb", o[0].detach().clone()))]
    for i, layer in enumerate(model.backbone.layers):
        handles.append(layer.register_forward_hook(lambda m, a, o, i=i: captured.__setitem__("h.%d" % i, o[0].detach().clone())))
        if layer.block_type == "moe":
            handles.append(layer.mixer.gate.register_forward_hook(lambda m, a, o, i=i: routes.__setitem__("route.%d" % i, o[0].detach().to(torch.int32).clone())))
    handles.append(model.backbone.norm_f.register_forward_hook(lambda m, a, o: captured.__setitem__("final", o[0].detach().clone())))
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
        for h in handles:
            h.remove()
        sequence = ids.clone()
        for _ in range(GREEDY):
            step = model(input_ids=sequence, use_cache=False).logits[0, -1]
            sequence = torch.cat([sequence, step.argmax().view(1, 1)], dim=1)
    ref = {"ids": ids[0].to(torch.int32), "logits": logits, "greedy": sequence[0, TOKENS:].to(torch.int32)}
    ref.update({k: v.float().contiguous() for k, v in captured.items()})
    ref.update({k: v.contiguous() for k, v in routes.items()})
    save_file(ref, str(out / "reference.safetensors"))
    for sub in (".hf", ".hf-modules", "code"):
        shutil.rmtree(out / sub, ignore_errors=True)
    print("wrote", sorted(p.name for p in out.iterdir()), "layers", cfg.layers_block_type, "greedy", ref["greedy"].tolist())


if __name__ == "__main__":
    main()
