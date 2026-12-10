"""What the project's low-bit weights cost a HYBRID MoE model (Mamba-2 + attention + mixture of experts), in nats a token (PERF-204; the same ibm-granite/granite-4.0-h-tiny and the same two texts as PERF-193, exchange-precision-moe.py).

The weights are quantized the way the engine's low-bit copies are (crates/mesh-engine/src/bf16/select.rs, the PLAIN quantizer of ADR 0097): groups of 32 weights, one 16-bit (BF16) scale per group = max|w| / 2^bits, 2^bits uniform levels
over [-max, max] read back at the middle of each level (value = scale * (2 * code + 1 - levels)); the code is floor((w + max) / (2 * max / levels)) clamped to 0..levels-1. The groups run along the input axis of a matrix, except for an
expert's down matrix, where (as in the engine, which keeps it neuron-major) they run along the output axis. The weights are quantized and dequantized (computed in float32 from the values the codes stand for): what the engine's kernels
compute from the codes, up to the order of the additions. Activations stay float32; the exchange is not simulated (plain). The reference is the model's own float32 arithmetic on its BF16 weights.

Variants (bits of gate and up / bits of down; 'attention' q, k / v, o as in the dense-lowbit report):
  plain      no quantization (the reference)
  exp45      experts (routed and shared): gate and up 4 bits, down 5 bits (the setting that kept OLMoE: +0.0003 nats, PERF-142)
  exp4       experts: 4 bits everywhere (the plain 4 bits that cost OLMoE +0.0635)
  mamba45    the Mamba-2 input projection at 4 bits and its output projection at 5 (all 36 Mamba-2 layers), everything else exact
  attn45     the attention's q, k at 4 bits and v, o at 5 (4 layers), everything else exact
  all45      exp45 + mamba45 + attn45
Reported per text: nats a token against the reference (the paired mean difference with its standard error over the positions), KL(plain || variant), how often the top-1 token is the same, the relative RMS error of the weights.
Usage: python -I quant-quality-moe.py MODEL_DIR TOKENS TEXTFILE [TEXTFILE ...]  (a text = files joined by '|'; PRECISION_RESUME=path saves the states after every layer)
"""
import copy
import importlib.util
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ep", os.path.join(HERE, "exchange-precision-moe.py"))
ep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ep)

GROUP = 32
MODES = ("plain", "exp45", "exp4", "mamba45", "attn45", "all45")
ERR = {"sum_sq_diff": 0.0, "sum_sq": 0.0}


def quantize_along_last(w, bits):
    """The plain quantizer of the engine on the last axis of `w` (a multiple of 32), returned as the values the codes stand for."""
    assert w.shape[-1] % GROUP == 0, w.shape
    levels = float(1 << bits)
    g = w.reshape(*w.shape[:-1], w.shape[-1] // GROUP, GROUP)
    mx = g.abs().amax(dim=-1, keepdim=True)
    scale = (mx / levels).to(torch.bfloat16).to(torch.float32)
    step = 2.0 * mx / levels
    safe = torch.where(step > 0, step, torch.ones_like(step))
    code = torch.floor((g + mx) / safe).clamp(0, levels - 1)
    deq = scale * (2.0 * code + 1.0 - levels)
    deq = torch.where(mx > 0, deq, torch.zeros_like(deq))
    return deq.reshape(w.shape)


def quantize_tensor(t, bits, axis=-1):
    q = quantize_along_last(t.transpose(axis, -1), bits).transpose(axis, -1) if axis != -1 else quantize_along_last(t, bits)
    ERR["sum_sq_diff"] += float(((q - t) ** 2).sum())
    ERR["sum_sq"] += float((t**2).sum())
    return q.contiguous()


@torch.no_grad()
def quantized_copy(layer, mode):
    """A copy of the (float32) layer with the weights `mode` says replaced by the values their low-bit copies stand for."""
    if mode == "plain":
        return layer
    q = copy.deepcopy(layer)
    experts = mode in ("exp45", "exp4", "all45")
    mamba = mode in ("mamba45", "all45")
    attn = mode in ("attn45", "all45")
    down_bits = 4 if mode == "exp4" else 5
    if experts:
        moe, shared = q.block_sparse_moe, q.shared_mlp
        moe.experts.gate_up_proj.data = quantize_tensor(moe.experts.gate_up_proj.data, 4)  # [E, 2 * inter, hidden], groups along the input (hidden)
        moe.experts.down_proj.data = quantize_tensor(moe.experts.down_proj.data, down_bits, axis=-2)  # [E, hidden, inter]: groups along the output axis, as the neuron-major down matrix of the engine
        shared.input_linear.weight.data = quantize_tensor(shared.input_linear.weight.data, 4)
        shared.output_linear.weight.data = quantize_tensor(shared.output_linear.weight.data, down_bits, axis=-2)
    if mamba and q.mamba is not None:
        q.mamba.in_proj.weight.data = quantize_tensor(q.mamba.in_proj.weight.data, 4)
        q.mamba.out_proj.weight.data = quantize_tensor(q.mamba.out_proj.weight.data, 5)
    if attn and q.mamba is None:
        a = q.self_attn
        a.q_proj.weight.data = quantize_tensor(a.q_proj.weight.data, 4)
        a.k_proj.weight.data = quantize_tensor(a.k_proj.weight.data, 4)
        a.v_proj.weight.data = quantize_tensor(a.v_proj.weight.data, 5)
        a.o_proj.weight.data = quantize_tensor(a.o_proj.weight.data, 5)
    return q


@torch.no_grad()
def run(model_dir, id_list, modes, log=None, resume_path=None):
    cfg = ep.AutoConfig.from_pretrained(model_dir)
    cfg._attn_implementation = "sdpa"
    ckpt = ep.Checkpoint(model_dir)
    assert cfg.tie_word_embeddings
    embed = ckpt.get("model.embed_tokens.weight").to(torch.float32)
    hs, masks = {}, {}
    for t, ids in enumerate(id_list):
        emb = embed[ids] * cfg.embedding_multiplier
        kw = {"config": cfg, "inputs_embeds": emb, "attention_mask": None, "past_key_values": None}
        masks[t] = {"full_attention": ep.create_causal_mask(**kw), "linear_attention": ep.create_recurrent_attention_mask(**kw)}
        for m in modes:
            hs[(t, m)] = emb.clone()
    start_layer, errs = 0, {m: [0.0, 0.0] for m in modes}
    if resume_path and os.path.exists(resume_path):
        saved = torch.load(resume_path, weights_only=False)
        if saved["modes"] == list(modes) and len(saved["ids"]) == len(id_list) and all(torch.equal(a, b) for a, b in zip(saved["ids"], id_list)):
            hs, start_layer, errs = saved["hs"], saved["layer"], saved["errs"]
            if log:
                log("resumed after layer %d" % start_layer)
    for i in range(start_layer, cfg.num_hidden_layers):
        started = time.time()
        layer = ep.load_layer(ckpt, cfg, i)
        kind = layer.block_type
        ep.state["mode"] = "plain"
        for m in modes:
            ERR["sum_sq_diff"] = ERR["sum_sq"] = 0.0
            lq = quantized_copy(layer, m)
            errs[m][0] += ERR["sum_sq_diff"]
            errs[m][1] += ERR["sum_sq"]
            for t in range(len(id_list)):
                ep.state["tag"] = t
                hs[(t, m)] = ep.layer_forward(lq, hs[(t, m)], masks[t][kind])
            if lq is not layer:
                del lq
        del layer
        if resume_path:
            torch.save({"layer": i + 1, "hs": hs, "errs": errs, "modes": list(modes), "ids": list(id_list)}, resume_path + ".tmp")
            os.replace(resume_path + ".tmp", resume_path)
        if log:
            log("layer %d/%d (%s) %.1f s" % (i + 1, cfg.num_hidden_layers, kind, time.time() - started))
    norm = ep.GraniteMoeHybridRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight.data = ckpt.get("model.norm.weight").to(torch.float32)
    return {k: norm(v)[0] for k, v in hs.items()}, errs, embed, cfg


@torch.no_grad()
def score_positions(h, base_h, head, scaling, ids, chunk=256):
    """Per-position next-token cost of `h` and of the reference, the KL(reference || h) summed and the top-1 agreement."""
    n = h.shape[0] - 1
    nll, nll0, kl, same = [], [], 0.0, 0.0
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        lp = F.log_softmax((h[lo:hi] @ head.T) / scaling, dim=-1)
        l0 = F.log_softmax((base_h[lo:hi] @ head.T) / scaling, dim=-1)
        tgt = ids[0, lo + 1 : hi + 1, None]
        nll.append(-lp.gather(1, tgt)[:, 0])
        nll0.append(-l0.gather(1, tgt)[:, 0])
        kl += (l0.exp() * (l0 - lp)).sum().item()
        same += (lp.argmax(-1) == l0.argmax(-1)).sum().item()
    return torch.cat(nll), torch.cat(nll0), kl / n, same / n


def main():
    model_dir, tokens, specs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    tok = ep.AutoTokenizer.from_pretrained(model_dir)
    id_list, names = [], []
    for spec_ in specs:
        files = spec_.split("|")
        text = "".join(open(f, encoding="utf-8", errors="replace").read() + "\n" for f in files)
        ids = tok(text, return_tensors="pt").input_ids[:, :tokens]
        id_list.append(ids)
        names.append([f.replace("\\", "/").rsplit("/", 1)[-1] for f in files])
        print(json.dumps({"text": len(names) - 1, "files": names[-1], "tokens": int(ids.shape[1])}), flush=True)
    finals, errs, head, cfg = run(model_dir, id_list, MODES, log=lambda s: print(s, flush=True), resume_path=os.environ.get("PRECISION_RESUME"))
    scaling = float(cfg.logits_scaling)
    print("relative RMS error of the quantized weights (all layers):", json.dumps({m: round(math.sqrt(e[0] / e[1]), 4) if e[1] else 0.0 for m, e in errs.items()}), flush=True)
    for t, ids in enumerate(id_list):
        print("== text %d: %s" % (t, " + ".join(names[t])), flush=True)
        base_h = finals[(t, "plain")]
        print("%-9s %10s %12s %9s %12s %10s" % ("variant", "nats/token", "vs plain", "+-1 SE", "KL(plain||v)", "top-1 same"), flush=True)
        results = {}
        for m in MODES:
            nll, nll0, kl, same = score_positions(finals[(t, m)], base_h, head, scaling, ids)
            d = nll - nll0
            mean, se = d.mean().item(), (d.std().item() / math.sqrt(d.numel())) if m != "plain" else 0.0
            results[m] = {"nats": nll.mean().item(), "diff": mean, "se": se, "kl": kl, "top1_same": same}
            print("%-9s %10.4f %+12.4f %9.4f %12.5f %9.1f%%" % (m, nll.mean().item(), mean, se, kl, 100 * same), flush=True)
        print(json.dumps({"text": t, **results}), flush=True)


if __name__ == "__main__":
    main()
