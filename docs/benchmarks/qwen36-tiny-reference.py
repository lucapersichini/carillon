"""A TINY RANDOM Qwen3.5/3.6 mixture-of-experts text model and the reference outputs of transformers' own code (`modeling_qwen3_5_moe.py`, float32, CPU): what the Rust adapter of ADR 0103 is checked against (step 2).

The model has the layout of the published checkpoint of Qwen3.6-35B-A3B (revision 345d467b117d1fd5eda9b879a5988de9ae5f47a7): the names `model.language_model.layers.N...` and `lm_head.weight`, the experts of a layer in two fused
tensors (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`), the sizes cut down and the weights random. Eight layers, `LLLF LLLF` (gated delta-net three times, then full attention), every count a multiple of 8 so that rings
of 1, 2, 4 and 8 nodes can be tried.

Written to OUT_DIR:
  config.json            the published layout of the config (a vision tower is declared, tiny, only so that the reference's multimodal class loads the folder; it has no weights here)
  model.safetensors      the weights: BF16, except the delta-net's `A_log` and `dt_bias` as F32 (an assumption: the published dtypes are read at step 5)
  reference.safetensors  `ids` (100 tokens: more than one chunk of the reference's chunked delta rule), `emb`, `mix.N` (output of the attention of layer N), `h.N` (after layer N), `final`, `logits`, `route.N`
                         and `route_weight.N` (the experts of each position and their weights), `cached_logits` (positions 64.. read one token at a time after the first 64), `greedy`

Checked here before anything is written is trusted: the multimodal class of the reference loads the folder with no unexpected and no mismatched key and with nothing missing but the vision tower, and gives the
same logits. The values of the weights are rounded to BF16 and read back as float32, so the reference computes on the numbers the file holds.

Usage: python -I qwen36-tiny-reference.py OUT_DIR      (needs torch (CPU), transformers with `qwen3_5_moe`; run on 2026-11-27 with torch 2.15.0 and transformers 5.24.1)
"""
import json
import os
import shutil
import sys
from pathlib import Path

TOKENS = 100
PREFILL = 64
GREEDY = 6
TEXT = dict(
    model_type="qwen3_5_moe_text", vocab_size=128, hidden_size=64, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=2, head_dim=16, hidden_act="silu", max_position_embeddings=4096,
    rms_norm_eps=1e-6, attention_bias=False, linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=8, linear_num_value_heads=16, moe_intermediate_size=16,
    shared_expert_intermediate_size=16, num_experts=8, num_experts_per_tok=2, tie_word_embeddings=False, bos_token_id=1, eos_token_id=2, pad_token_id=0,
    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2,
    rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25, mrope_section=[1, 1, 0], mrope_interleaved=True),
)
VISION = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, in_channels=3, patch_size=16, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=64, num_position_embeddings=16)
KEEP_F32 = (".A_log", ".dt_bias")


def randomize(torch, model, gen):
    def randn(*shape):
        return torch.randn(*shape, generator=gen)

    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(".A_log"):
                p.copy_(torch.log(1 + 15 * torch.rand(p.shape, generator=gen)))
            elif name.endswith(".dt_bias"):
                p.copy_(0.5 * randn(*p.shape))
            elif name.endswith("conv1d.weight"):
                p.copy_(0.4 * randn(*p.shape))
            elif "norm" in name and p.ndim == 1:
                p.copy_(0.15 * randn(*p.shape))  # the norms are zero-centred: x / rms(x) * (1 + w); the delta-net's output norm is w * x / rms(x) (below)
                if name.endswith("linear_attn.norm.weight"):
                    p.add_(1.0)
            elif name.endswith("mlp.gate.weight"):
                p.copy_(0.6 * randn(*p.shape))
            elif name.endswith("embed_tokens.weight"):
                p.copy_(0.7 * randn(*p.shape))
            elif name.endswith("experts.gate_up_proj") or name.endswith("experts.down_proj"):
                p.copy_(randn(*p.shape) / p.shape[-1] ** 0.5)
            elif p.ndim == 2:
                p.copy_(randn(*p.shape) / p.shape[-1] ** 0.5)
            else:
                raise SystemExit("no rule for the parameter %s of shape %s" % (name, tuple(p.shape)))
            if not name.endswith(KEEP_F32):
                p.copy_(p.bfloat16().float())


def main():
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for var, value in dict(HF_HOME=out / ".hf", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false").items():
        os.environ[var] = str(value)
    import torch
    import transformers
    from safetensors.torch import save_file
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeForConditionalGeneration

    torch.set_num_threads(1)
    cfg = Qwen3_5MoeTextConfig(**{k: v for k, v in TEXT.items() if k != "model_type"})
    torch.manual_seed(11)
    model = Qwen3_5MoeForCausalLM(cfg).float().eval()
    assert model.config.layer_types == TEXT["layer_types"]
    gen = torch.Generator().manual_seed(12)
    randomize(torch, model, gen)

    published = {}
    for name, value in model.state_dict().items():
        key = name if name.startswith("lm_head.") else "model.language_model." + name[len("model."):]
        value = value.detach().clone().contiguous()
        published[key] = value.float() if name.endswith(KEEP_F32) else value.bfloat16()
    save_file(published, str(out / "model.safetensors"), metadata={"format": "pt"})
    config = dict(architectures=["Qwen3_5MoeForConditionalGeneration"], model_type="qwen3_5_moe", tie_word_embeddings=False, image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123,
                  text_config=dict(TEXT, dtype="bfloat16"), vision_config=VISION)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    ids = torch.randint(3, cfg.vocab_size, (1, TOKENS), generator=gen)
    captured = {}
    inner = model.model
    handles = [inner.embed_tokens.register_forward_hook(lambda m, a, o: captured.__setitem__("emb", o[0].detach().clone()))]
    for i, layer in enumerate(inner.layers):
        mixer = layer.linear_attn if layer.block_type == "linear_attention" else layer.self_attn
        handles.append(mixer.register_forward_hook(lambda m, a, o, i=i: captured.__setitem__("mix.%d" % i, (o[0] if isinstance(o, tuple) else o).detach().reshape(TOKENS, -1).clone())))
        handles.append(layer.register_forward_hook(lambda m, a, o, i=i: captured.__setitem__("h.%d" % i, (o[0] if isinstance(o, tuple) else o).detach().reshape(TOKENS, -1).clone())))

        def routes(m, a, o, i=i):
            captured["route.%d" % i] = o[2].detach().to(torch.int32).clone()
            captured["route_weight.%d" % i] = o[1].detach().float().clone()

        handles.append(layer.mlp.gate.register_forward_hook(routes))
    handles.append(inner.norm.register_forward_hook(lambda m, a, o: captured.__setitem__("final", o[0].detach().clone())))
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits[0].float().clone()
        for h in handles:
            h.remove()

        # the first PREFILL tokens at once, then one at a time with the cache
        cache = DynamicCache(config=model.config)
        model(input_ids=ids[:, :PREFILL], cache=cache, use_cache=True)
        cached = torch.cat([model(input_ids=ids[:, t:t + 1], cache=cache, use_cache=True).logits[0].float() for t in range(PREFILL, TOKENS)])
        cached_gap = float((cached - logits[PREFILL:]).abs().max())

        sequence = ids.clone()
        for _ in range(GREEDY):
            step = model(input_ids=sequence, use_cache=False).logits[0, -1]
            sequence = torch.cat([sequence, step.argmax().view(1, 1)], dim=1)

        # the check of the step: the reference reads every tensor of the published layout
        loaded, info = Qwen3_5MoeForConditionalGeneration.from_pretrained(str(out), output_loading_info=True, dtype=torch.float32)
        missing = [k for k in info["missing_keys"] if not k.startswith("model.visual.")]
        assert not missing and not info["unexpected_keys"] and not info["mismatched_keys"], (missing[:5], list(info["unexpected_keys"])[:5], list(info["mismatched_keys"])[:5])
        reread = loaded.eval()(input_ids=ids, use_cache=False).logits[0].float()
        reread_gap = float((reread - logits).abs().max())
        assert reread_gap < 1e-5, ("the folder read back gives other logits", reread_gap)

    reference = {"ids": ids[0].to(torch.int32), "logits": logits, "cached_logits": cached, "greedy": sequence[0, TOKENS:].to(torch.int32)}
    reference.update({k: v.contiguous() if v.dtype == torch.int32 else v.float().contiguous() for k, v in captured.items()})
    save_file(reference, str(out / "reference.safetensors"))
    shutil.rmtree(out / ".hf", ignore_errors=True)
    top2 = torch.topk(logits, 2, dim=-1).values
    print("transformers", transformers.__version__, "torch", torch.__version__)
    print("tensors", len(published), "read back: nothing missing but the vision tower, nothing unexpected; logits gap %.1e" % reread_gap)
    print("cached against whole read: largest logit gap %.1e; largest logit %.2f; smallest margin of the top choice %.2e" % (cached_gap, float(logits.abs().max()), float((top2[:, 0] - top2[:, 1]).min())))
    print("greedy", reference["greedy"].tolist())
    print("layer 0 names", sorted(k[len("model.language_model.layers.0."):] for k in published if k.startswith("model.language_model.layers.0.")))
    print("layer 3 names", sorted(k[len("model.language_model.layers.3."):] for k in published if k.startswith("model.language_model.layers.3.self_attn.")))
    print("files", {p.name: p.stat().st_size for p in out.iterdir() if p.is_file()})


if __name__ == "__main__":
    main()
