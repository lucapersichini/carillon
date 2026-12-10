"""A small checkpoint in the REAL Qwen3.6-35B-A3B layout, for rehearsing the all-layers check (`qwen36-streamed-reference.py` + `crates/mesh-model/examples/qwen36-real-check.rs`) without the 67 GB of the real weights.

What is as in the published checkpoint: the key names (`model.language_model.`, `lm_head.weight`, the draft head `mtp.*`), the fused experts (`mlp.experts.gate_up_proj` [E, 2*W, H] and `down_proj` [E, H, W]), BF16 weights, several shards with a
`model.safetensors.index.json`, and a `config.json` with `text_config` (the real one, taken from a real config file, with the layer count, the layer types, the experts and the vocabulary changed). What is not: random
weights, 16 experts instead of 256, a vocabulary of 4,096 and, by default, 8 layers. The widths of the stream, the heads and the experts' neurons are the real ones. Its answers mean nothing.

python qwen36-real-layout-standin.py OUT_DIR REAL_CONFIG_JSON [--layers 8] [--experts 16] [--shards 3]     (needs torch and safetensors)
"""
import argparse
import json
import pathlib

import torch
from safetensors.torch import save_file

P = "model.language_model."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("config", help="the real config.json")
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--experts", type=int, default=16)
    p.add_argument("--shards", type=int, default=3)
    p.add_argument("--vocab", type=int, default=4096)
    a = p.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(pathlib.Path(a.config).read_text())
    t = config["text_config"]
    types = ["full_attention" if i % t["full_attention_interval"] == t["full_attention_interval"] - 1 else "linear_attention" for i in range(a.layers)]
    t.update(num_hidden_layers=a.layers, layer_types=types, num_experts=a.experts, vocab_size=a.vocab)
    H, W, E = t["hidden_size"], t["moe_intermediate_size"], a.experts
    heads, kv, hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    kh, vh, kd, vd, kernel = t["linear_num_key_heads"], t["linear_num_value_heads"], t["linear_key_head_dim"], t["linear_value_head_dim"], t["linear_conv_kernel_dim"]
    torch.manual_seed(7)

    def matrix(*shape):
        return (torch.randn(*shape) * 0.02).to(torch.bfloat16)

    def small(*shape):
        return (1 + torch.randn(*shape) * 0.02).to(torch.bfloat16)  # norm weights, BF16 as published

    channels, values, q, kvw = 2 * kh * kd + vh * vd, vh * vd, heads * hd, kv * hd
    tensors = {P + "embed_tokens.weight": matrix(a.vocab, H), P + "norm.weight": small(H), "lm_head.weight": matrix(a.vocab, H)}

    def layer(prefix, block):
        tensors[prefix + "input_layernorm.weight"] = small(H)
        tensors[prefix + "post_attention_layernorm.weight"] = small(H)
        if block == "linear_attention":
            m = prefix + "linear_attn."
            tensors[m + "in_proj_qkv.weight"] = matrix(channels, H)
            tensors[m + "in_proj_z.weight"] = matrix(values, H)
            tensors[m + "in_proj_a.weight"] = matrix(vh, H)
            tensors[m + "in_proj_b.weight"] = matrix(vh, H)
            tensors[m + "conv1d.weight"] = matrix(channels, 1, kernel)
            tensors[m + "A_log"] = (torch.randn(vh) * 0.1).to(torch.bfloat16)
            tensors[m + "dt_bias"] = (torch.randn(vh) * 0.1).to(torch.bfloat16)
            tensors[m + "norm.weight"] = small(vd)
            tensors[m + "out_proj.weight"] = matrix(H, values)
        else:
            m = prefix + "self_attn."
            tensors[m + "q_proj.weight"] = matrix(2 * q, H)
            tensors[m + "k_proj.weight"] = matrix(kvw, H)
            tensors[m + "v_proj.weight"] = matrix(kvw, H)
            tensors[m + "o_proj.weight"] = matrix(H, q)
            tensors[m + "q_norm.weight"] = small(hd)
            tensors[m + "k_norm.weight"] = small(hd)
        m = prefix + "mlp."
        tensors[m + "gate.weight"] = matrix(E, H)
        tensors[m + "experts.gate_up_proj"] = matrix(E, 2 * W, H)
        tensors[m + "experts.down_proj"] = matrix(E, H, W)
        tensors[m + "shared_expert.gate_proj.weight"] = matrix(W, H)
        tensors[m + "shared_expert.up_proj.weight"] = matrix(W, H)
        tensors[m + "shared_expert.down_proj.weight"] = matrix(H, W)
        tensors[m + "shared_expert_gate.weight"] = matrix(1, H)

    for i, block in enumerate(types):
        layer(f"{P}layers.{i}.", block)
    layer("mtp.layers.0.", "full_attention")
    tensors["mtp.fc.weight"] = matrix(H, 2 * H)
    for name in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
        tensors[f"mtp.{name}.weight"] = small(H)
    # shards: the keys in order, cut into `--shards` parts of about the same size
    names = sorted(tensors)
    total = sum(tensors[n].numel() * tensors[n].element_size() for n in names)
    weight_map, shard, size, parts = {}, 0, 0, [{}]
    for n in names:
        nbytes = tensors[n].numel() * tensors[n].element_size()
        if size and size + nbytes > total / a.shards and shard < a.shards - 1:
            shard, size = shard + 1, 0
            parts.append({})
        parts[shard][n] = tensors[n]
        size += nbytes
    for k, part in enumerate(parts):
        file = "model-%05d-of-%05d.safetensors" % (k + 1, len(parts))
        save_file(part, out / file, metadata={"format": "pt"})
        weight_map.update({n: file for n in part})
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print("written", out, "layers", a.layers, "experts", E, "shards", len(parts), "bytes", total)


if __name__ == "__main__":
    main()
