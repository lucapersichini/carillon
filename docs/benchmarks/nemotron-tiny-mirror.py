"""An independent re-derivation of the Nemotron-H forward pass in plain numpy (float32, sequential recurrence, none of the model's code), checked against the reference outputs the model's own code produced
(`nemotron-tiny-reference.py`): the second source that the Rust adapter's maths is checked by. It also runs two WRONG variants of the Mamba-2 gated norm, to show that the check can fail: the model norms each group of
`inner / n_groups` values; a share of a layer that holds half a group (two owners a group) would norm its own half, and the whole width as one group is the other extreme.
Usage: python -I nemotron-tiny-mirror.py [FIXTURE_DIR]   (default: crates/mesh-model/tests/data/nemotron-tiny; torch is used only to read the BF16 tensors; needs numpy, safetensors)"""
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "crates/mesh-model/tests/data/nemotron-tiny"
cfg = json.loads((d / "config.json").read_text())
W = {k: v.float().numpy() for k, v in load_file(str(d / "model.safetensors")).items()}
R = {k: v.float().numpy() if v.dtype.is_floating_point else v.numpy() for k, v in load_file(str(d / "reference.safetensors")).items()}
H, EPS = cfg["hidden_size"], cfg["layer_norm_epsilon"]
pattern = cfg["hybrid_override_pattern"]
f32 = np.float32


def rms(x, w, eps=EPS):
    x = x.astype(f32)
    return (w * (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps))).astype(f32)


def silu(x):
    return (x / (1 + np.exp(-x))).astype(f32)


def softplus(x):
    return np.log1p(np.exp(x)).astype(f32)


def mamba(x, p, norm_group_mode="group"):
    heads, hd, st, g, K = cfg["mamba_num_heads"], cfg["mamba_head_dim"], cfg["ssm_state_size"], cfg["n_groups"], cfg["conv_kernel"]
    inner = heads * hd
    proj = x @ W[p + "in_proj.weight"].T
    z, xbc, dt = proj[:, :inner], proj[:, inner:inner + inner + 2 * g * st], proj[:, inner + inner + 2 * g * st:]
    T = x.shape[0]
    cw, cb = W[p + "conv1d.weight"][:, 0, :], W[p + "conv1d.bias"]
    pad = np.concatenate([np.zeros((K - 1, xbc.shape[1]), f32), xbc], 0)
    conv = sum(pad[k:k + T] * cw[:, k] for k in range(K)) + cb
    conv = silu(conv)
    xs, Bm, Cm = conv[:, :inner], conv[:, inner:inner + g * st], conv[:, inner + g * st:]
    dt = softplus(dt + W[p + "dt_bias"])
    A = -np.exp(W[p + "A_log"].astype(f32))
    S = np.zeros((heads, hd, st), f32)
    y = np.zeros((T, inner), f32)
    per = heads // g
    for t in range(T):
        for h in range(heads):
            grp = h // per
            b, c = Bm[t, grp * st:(grp + 1) * st], Cm[t, grp * st:(grp + 1) * st]
            xv = xs[t, h * hd:(h + 1) * hd]
            S[h] = np.exp(dt[t, h] * A[h]) * S[h] + (dt[t, h] * xv)[:, None] * b[None, :]
            y[t, h * hd:(h + 1) * hd] = S[h] @ c + W[p + "D"][h] * xv
    gated = y * silu(z)  # the gate is applied BEFORE the norm
    w = W[p + "norm.weight"]
    if norm_group_mode == "group":
        gs = inner // g
        out = np.concatenate([rms(gated[:, i * gs:(i + 1) * gs], w[i * gs:(i + 1) * gs], 1e-5) for i in range(g)], 1)
    elif norm_group_mode == "half":  # each of two owners of a group norms its own half of the group's values
        gs = inner // g // 2
        out = np.concatenate([rms(gated[:, i * gs:(i + 1) * gs], w[i * gs:(i + 1) * gs], 1e-5) for i in range(2 * g)], 1)
    else:  # the whole inner width as one group (what a share that is not a whole group would compute)
        out = rms(gated, w, 1e-5)
    return out @ W[p + "out_proj.weight"].T


def moe(x, p):
    E, k = cfg["n_routed_experts"], cfg["num_experts_per_tok"]
    scores = 1 / (1 + np.exp(-(x.astype(f32) @ W[p + "gate.weight"].T)))
    choice = scores + W[p + "gate.e_score_correction_bias"]
    idx = np.argsort(-choice, axis=1, kind="stable")[:, :k]
    wts = np.take_along_axis(scores, idx, 1)
    wts = wts / (wts.sum(1, keepdims=True) + 1e-20) * cfg["routed_scaling_factor"]
    out = np.zeros_like(x)

    def mlp(v, q):
        a = np.maximum(v @ W[q + "up_proj.weight"].T, 0)
        return (a * a) @ W[q + "down_proj.weight"].T

    for t in range(x.shape[0]):
        for j in range(k):
            out[t] += wts[t, j] * mlp(x[t:t + 1], p + "experts.%d." % idx[t, j])[0]
    return out + mlp(x, p + "shared_experts."), idx


def attention(x, p):
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    T = x.shape[0]
    q = (x @ W[p + "q_proj.weight"].T).reshape(T, nh, hd)
    k = (x @ W[p + "k_proj.weight"].T).reshape(T, nkv, hd)
    v = (x @ W[p + "v_proj.weight"].T).reshape(T, nkv, hd)
    out = np.zeros((T, nh, hd), f32)
    for h in range(nh):
        kv = h // (nh // nkv)
        s = q[:, h] @ k[:, kv].T / np.sqrt(hd)
        s = np.where(np.tril(np.ones((T, T), bool)), s, -np.inf)
        s = np.exp(s - s.max(1, keepdims=True))
        out[:, h] = (s / s.sum(1, keepdims=True)) @ v[:, kv]
    return out.reshape(T, nh * hd) @ W[p + "o_proj.weight"].T


def run(norm_group_mode):
    ids = R["ids"].astype(int)
    h = W["backbone.embeddings.weight"][ids]
    worst = {"emb": float(np.abs(h - R["emb"]).max())}
    for i, kind in enumerate(pattern):
        p = "backbone.layers.%d.mixer." % i
        x = rms(h, W["backbone.layers.%d.norm.weight" % i])
        if kind == "M":
            y = mamba(x, p, norm_group_mode)
        elif kind == "E":
            y, idx = moe(x, p)
            ref_idx = R["route.%d" % i]
            same = np.mean([set(a) == set(b) for a, b in zip(idx.tolist(), ref_idx.tolist())])
            worst["route.%d same sets" % i] = float(same)
        else:
            y = attention(x, p)
        h = h + y
        worst["h.%d" % i] = float(np.abs(h - R["h.%d" % i]).max())
    final = rms(h, W["backbone.norm_f.weight"])
    worst["final"] = float(np.abs(final - R["final"]).max())
    logits = final @ W["lm_head.weight"].T
    worst["logits"] = float(np.abs(logits - R["logits"]).max())
    worst["top1 same"] = float(np.mean(logits.argmax(1) == R["logits"].argmax(1)))
    return worst


LABELS = {"group": "each group of inner / n_groups values (the model's)", "half": "half a group (two owners a group, each norms its own half): WRONG", "whole": "the whole width as one group: WRONG"}
for mode in ("group", "half", "whole"):
    print("== gated norm over", LABELS[mode])
    for k, v in run(mode).items():
        print("  %-18s %.3g" % (k, v))
