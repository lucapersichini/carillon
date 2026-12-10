"""A stand-in checkpoint for rehearsing the Qwen3.6 ring: the real widths of the stream, the heads and the experts' neurons, so that sixteen nodes split it and the messages are as long as the real model's, but only
four layers (three of linear attention, one of full), sixteen experts instead of 256 and a vocabulary of 4,096, random weights. A draft head of the same shape (`mtp.*`, PERF-281). About 0.65 GB. Its answers mean
nothing.

python qwen36-standin.py OUT_DIR [--layers N] [--width W]   (needs torch and safetensors)

--layers 40 gives the real model's count (every fourth a full attention): 80 sums a token, as on the real ring; --width narrows the experts so that a node computes less. Unless given, 4 layers of width 512.
"""

import argparse
import json
import pathlib

import torch
from safetensors.torch import save_file

H, VOCAB, EXPERTS, TOP, WIDTH = 2048, 4096, 16, 8, 512
HEADS, KV, HEAD_DIM = 16, 2, 256
KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM, KERNEL = 16, 32, 128, 128, 4
BLOCKS = ["linear_attention"] * 3 + ["full_attention"]


def main():
    global WIDTH, BLOCKS
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--layers", type=int, default=len(BLOCKS))
    p.add_argument("--width", type=int, default=WIDTH)
    a = p.parse_args()
    WIDTH, BLOCKS = a.width, ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(a.layers)]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1)

    def matrix(*shape):
        return (torch.randn(*shape) * 0.02).to(torch.bfloat16)

    def small(*shape):
        return torch.randn(*shape) * 0.02

    channels, values = 2 * KEY_HEADS * KEY_DIM + VALUE_HEADS * VALUE_DIM, VALUE_HEADS * VALUE_DIM
    q, kv = HEADS * HEAD_DIM, KV * HEAD_DIM
    tensors = {"model.embed_tokens.weight": matrix(VOCAB, H), "model.norm.weight": small(H), "lm_head.weight": matrix(VOCAB, H)}

    def layer(p, block):
        tensors[p + "input_layernorm.weight"] = small(H)
        tensors[p + "post_attention_layernorm.weight"] = small(H)
        if block == "linear_attention":
            a = p + "linear_attn."
            tensors[a + "in_proj_qkv.weight"] = matrix(channels, H)
            tensors[a + "in_proj_z.weight"] = matrix(values, H)
            tensors[a + "in_proj_a.weight"] = matrix(VALUE_HEADS, H)
            tensors[a + "in_proj_b.weight"] = matrix(VALUE_HEADS, H)
            tensors[a + "conv1d.weight"] = small(channels, 1, KERNEL)
            tensors[a + "A_log"] = small(VALUE_HEADS)
            tensors[a + "dt_bias"] = small(VALUE_HEADS)
            tensors[a + "norm.weight"] = small(VALUE_DIM)
            tensors[a + "out_proj.weight"] = matrix(H, values)
        else:
            a = p + "self_attn."
            tensors[a + "q_proj.weight"] = matrix(2 * q, H)
            tensors[a + "k_proj.weight"] = matrix(kv, H)
            tensors[a + "v_proj.weight"] = matrix(kv, H)
            tensors[a + "o_proj.weight"] = matrix(H, q)
            tensors[a + "q_norm.weight"] = small(HEAD_DIM)
            tensors[a + "k_norm.weight"] = small(HEAD_DIM)
        m = p + "mlp."
        tensors[m + "gate.weight"] = matrix(EXPERTS, H)
        tensors[m + "experts.gate_up_proj"] = matrix(EXPERTS, 2 * WIDTH, H)
        tensors[m + "experts.down_proj"] = matrix(EXPERTS, H, WIDTH)
        tensors[m + "shared_expert.gate_proj.weight"] = matrix(WIDTH, H)
        tensors[m + "shared_expert.up_proj.weight"] = matrix(WIDTH, H)
        tensors[m + "shared_expert.down_proj.weight"] = matrix(H, WIDTH)
        tensors[m + "shared_expert_gate.weight"] = small(H)

    for i, block in enumerate(BLOCKS):
        layer(f"model.layers.{i}.", block)
    # the draft head after everything else, so that the model's weights are those of the stand-in without it
    layer("mtp.layers.0.", "full_attention")
    tensors["mtp.fc.weight"] = matrix(H, 2 * H)
    for name in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
        tensors[f"mtp.{name}.weight"] = small(H)
    save_file(tensors, out / "model.safetensors")
    config = {
        "model_type": "qwen3_5_moe_text", "hidden_act": "silu", "layer_types": BLOCKS, "num_hidden_layers": len(BLOCKS),
        "vocab_size": VOCAB, "hidden_size": H, "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HEAD_DIM,
        "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25},
        "linear_num_key_heads": KEY_HEADS, "linear_num_value_heads": VALUE_HEADS, "linear_key_head_dim": KEY_DIM, "linear_value_head_dim": VALUE_DIM,
        "linear_conv_kernel_dim": KERNEL, "num_experts": EXPERTS, "num_experts_per_tok": TOP, "moe_intermediate_size": WIDTH,
        "shared_expert_intermediate_size": WIDTH, "rms_norm_eps": 1e-6,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print("written", out)


if __name__ == "__main__":
    main()
