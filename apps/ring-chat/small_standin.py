"""A very small random checkpoint with the model's WHOLE vocabulary, so that the real ring program takes the ids of the
real tokenizer: for trying `ring_chat.py` against `qwen-ring-node --converse` on one PC. About 0.26 GB. What it writes
means nothing.

    python small_standin.py OUT_DIR [--sixteen]        (needs torch and safetensors)

`--sixteen`: 16 heads, so that it splits among 16 nodes (the supervisor's node files).
"""

import json
import pathlib
import sys

import torch
from safetensors.torch import save_file

H, VOCAB, EXPERTS, TOP, WIDTH = 256, 248320, 16, 8, 128
# 8 heads, value heads and experts' halves: the ring splits it up to 8 nodes
HEADS, KV, HEAD_DIM = 8, 2, 32
KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM, KERNEL = 8, 8, 32, 32, 4
BLOCKS = ["linear_attention", "linear_attention", "full_attention"]


def main():
    global HEADS, KEY_HEADS, VALUE_HEADS
    if "--sixteen" in sys.argv[2:]:
        HEADS = KEY_HEADS = VALUE_HEADS = 16
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1)

    def matrix(*shape):
        return (torch.randn(*shape) * 0.02).to(torch.bfloat16)

    def small(*shape):
        return torch.randn(*shape) * 0.02

    channels, values = 2 * KEY_HEADS * KEY_DIM + VALUE_HEADS * VALUE_DIM, VALUE_HEADS * VALUE_DIM
    q, kv = HEADS * HEAD_DIM, KV * HEAD_DIM
    tensors = {"model.embed_tokens.weight": matrix(VOCAB, H), "model.norm.weight": small(H), "lm_head.weight": matrix(VOCAB, H)}
    for i, block in enumerate(BLOCKS):
        p = f"model.layers.{i}."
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
