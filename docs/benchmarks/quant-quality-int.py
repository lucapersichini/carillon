"""What the INTEGER design of PERF-206 costs a HYBRID MoE model (Granite 4.0 H Tiny, the same model, texts and windows as PERF-193 and PERF-204), in nats a token against the model's own float32 arithmetic.

The design computes a matrix against an input rounded to 8 bits a group of 32 (one scale = max / 127, round to even, as `intmat::IntInput`), with the weights at 4 bits (the plain quantizer of ADR 0097, groups of 32, scale max / 2^bits, as PERF-204) or at 7 bits
(the byte codes of the kernel). The router sees the exact input: only the experts' (and the shared expert's) inputs are rounded. The exchange is not simulated (plain).

Variants:
  plain    the reference (the model's own float32 arithmetic on its BF16 weights)
  plainx   the same arithmetic through this script's own MoE path (a check: must be the reference to rounding)
  a8exp    the experts' and the shared expert's inputs rounded to 8 bits, the weights exact: what the 8-bit input alone costs
  up4      the routed experts' gate and up (the stage that reads the input: Nemotron's up projection) at 4 bits with the rounded input, down exact, shared expert exact
  up4sh    up4 and the shared expert's input_linear at 4 bits with the rounded input
  mam44    the Mamba-2 in and out projections at 4 bits, both inputs rounded (36 layers)
  mam47    the Mamba-2 in projection at 4 bits and the out projection at 7 bits, both inputs rounded
  int47    up4sh + mam47
Usage: python -I quant-quality-int.py MODEL_DIR TOKENS TEXTFILE [TEXTFILE ...]  (a text = files joined by '|'; PRECISION_RESUME=path saves the states after every layer)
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
spec = importlib.util.spec_from_file_location("qq", os.path.join(HERE, "quant-quality-moe.py"))
qq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qq)
ep = qq.ep

GROUP = 32
SPEC = {
    "plain": {},
    "plainx": {"custom": True},
    "a8exp": {"exp_act": True, "shared_act": True},
    "up4": {"exp_w": 4, "exp_act": True},
    "up4sh": {"exp_w": 4, "exp_act": True, "shared_w": 4, "shared_act": True},
    "mam44": {"mamba_in": 4, "mamba_out": 4},
    "mam47": {"mamba_in": 4, "mamba_out": 7},
    "int47": {"exp_w": 4, "exp_act": True, "shared_w": 4, "shared_act": True, "mamba_in": 4, "mamba_out": 7},
    "mam55": {"mamba_in": 5, "mamba_out": 5},
    "mam66": {"mamba_in": 6, "mamba_out": 6},
    "mam77": {"mamba_in": 7, "mamba_out": 7},
    "int55": {"exp_w": 4, "exp_act": True, "shared_w": 4, "shared_act": True, "mamba_in": 5, "mamba_out": 5},
    "int66": {"exp_w": 4, "exp_act": True, "shared_w": 4, "shared_act": True, "mamba_in": 6, "mamba_out": 6},
}
# INT_MODES="plain,mam55,..." chooses the variants of a run (the default is the first eight, PERF-206's first round)
MODES = tuple(os.environ["INT_MODES"].split(",")) if os.environ.get("INT_MODES") else tuple(list(SPEC)[:8])


def act8(x):
    """The input rounded to 8 bits a group of 32 along the last axis, as `IntInput::set` does: scale = max / 127, q = round_to_even(x * (127 / max))."""
    shape = x.shape
    g = x.reshape(*shape[:-1], shape[-1] // GROUP, GROUP)
    mx = g.abs().amax(dim=-1, keepdim=True)
    inverse = torch.where(mx > 0, 127.0 / mx, torch.zeros_like(mx))
    q = torch.round(g * inverse).clamp(-127, 127)
    return (q * (mx / 127.0)).reshape(shape)


def moe_forward(layer, x, sp):
    """The layer's routed experts and shared expert (the model's plain path), with the inputs of the experts rounded when `sp` says so; the router sees the exact input."""
    b, s, hdim = x.shape
    flat = x.reshape(-1, hdim)
    moe = layer.block_sparse_moe
    _, weights, index = moe.router(flat)
    experts = moe.experts
    xin = act8(flat) if sp.get("exp_act") else flat
    out = torch.zeros_like(flat)
    for e in index.unique().tolist():
        tok, pos = torch.where(index == e)
        gate, up = F.linear(xin[tok], experts.gate_up_proj[e]).chunk(2, dim=-1)
        o = F.linear(experts.act_fn(gate) * up, experts.down_proj[e]) * weights[tok, pos, None]
        out.index_add_(0, tok, o)
    shared = layer.shared_mlp
    sin = act8(flat) if sp.get("shared_act") else flat
    gate, up = shared.input_linear(sin).chunk(2, dim=-1)
    out = out + shared.output_linear(shared.activation(gate) * up)
    return out.view(b, s, hdim)


@torch.no_grad()
def variant_copy(layer, sp):
    if not sp or sp.get("custom") and len(sp) == 1:
        return layer
    q = copy.deepcopy(layer)
    if sp.get("exp_w"):
        q.block_sparse_moe.experts.gate_up_proj.data = qq.quantize_tensor(q.block_sparse_moe.experts.gate_up_proj.data, sp["exp_w"])
    if sp.get("shared_w"):
        q.shared_mlp.input_linear.weight.data = qq.quantize_tensor(q.shared_mlp.input_linear.weight.data, sp["shared_w"])
    if q.mamba is not None and sp.get("mamba_in"):
        q.mamba.in_proj.weight.data = qq.quantize_tensor(q.mamba.in_proj.weight.data, sp["mamba_in"])
        q.mamba.out_proj.weight.data = qq.quantize_tensor(q.mamba.out_proj.weight.data, sp["mamba_out"])
        q.mamba.in_proj.register_forward_pre_hook(lambda m, a: (act8(a[0]),))
        q.mamba.out_proj.register_forward_pre_hook(lambda m, a: (act8(a[0]),))
    return q


def layer_forward_var(layer, h, mask, sp):
    """`exchange-precision-moe.layer_forward` in plain mode, with this variant's MoE."""
    residual = h
    x = layer.input_layernorm(h)
    if layer.mamba is not None:
        y = layer.mamba(hidden_states=x, cache_params=None, attention_mask=mask)
    else:
        y, _ = layer.self_attn(hidden_states=x, attention_mask=mask, past_key_values=None, use_cache=False, position_embeddings=None)
    h = residual + y * layer.residual_multiplier
    residual = h
    x = layer.post_attention_layernorm(h)
    if sp.get("custom") or sp.get("exp_act") or sp.get("shared_act"):
        out = moe_forward(layer, x, sp)
    else:
        out = layer.block_sparse_moe(x) + layer.shared_mlp(x)
    return residual + out * layer.residual_multiplier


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
            qq.ERR["sum_sq_diff"] = qq.ERR["sum_sq"] = 0.0
            sp = SPEC[m]
            lq = variant_copy(layer, sp)
            errs[m][0] += qq.ERR["sum_sq_diff"]
            errs[m][1] += qq.ERR["sum_sq"]
            for t in range(len(id_list)):
                ep.state["tag"] = t
                hs[(t, m)] = layer_forward_var(lq, hs[(t, m)], masks[t][kind], sp)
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
            nll, nll0, kl, same = qq.score_positions(finals[(t, m)], base_h, head, scaling, ids)
            d = nll - nll0
            mean, se = d.mean().item(), (d.std().item() / math.sqrt(d.numel())) if m != "plain" else 0.0
            results[m] = {"nats": nll.mean().item(), "diff": mean, "se": se, "kl": kl, "top1_same": same}
            print("%-9s %10.4f %+12.4f %9.4f %12.5f %9.1f%%" % (m, nll.mean().item(), mean, se, kl, 100 * same), flush=True)
        print(json.dumps({"text": t, **results}), flush=True)


if __name__ == "__main__":
    main()
