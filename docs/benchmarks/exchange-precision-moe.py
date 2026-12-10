"""What rounding the exchanged partial sums to 16 bits costs a HYBRID MoE model (Mamba-2 + attention + mixture of experts), in nats a token (PERF-193; the dense proxy of PERF-184 is exchange-precision.py).

A tensor-parallel ring of 16 PCs adds up, after the mixer of every layer and after its experts, the partial outputs of the PCs: today as 32-bit floats. This script runs ibm-granite/granite-4.0-h-tiny (40 layers: 36 Mamba-2 and 4
attention, each followed by 64 experts with 6 active and a shared expert) with the activations in float32 (weights upcast exactly from their BF16 values, one layer at a time: the whole model in float32 would not fit)
and rounds what is exchanged to BF16 or FP16, in the order of the exchange. The EXCHANGE POINTS (two a layer, 80 in all):
  mixer     the Mamba-2 out_proj or the attention o_proj, split over 16 shards by input feature (a shard = 3 heads of the 48 of Mamba-2; for the attention the 1536 input features in 16 parts of 96, not aligned to the heads)
  experts   the 64 experts split over 16 owners (expert e on owner e % 16, 4 each), each owner adds the weighted outputs of its experts that were chosen, in float32, and ITS PART of the shared expert (its down projection split
            over 16 shards of 64 inputs); the owner's sum is what is sent
Variants, as in PERF-184 (each exchange point reduced the way `mode` says):
  plain      the model's own float32 arithmetic, no split (the reference)
  tree32     the split in 16, partials in float32 added in the order of a butterfly: the reordering alone
  star_bf16 / star_fp16   a hub: every partial rounded once, added in float32, the sum rounded once
  fly_bf16 / fly_fp16     a butterfly: the running sum rounded before each of the 4 swaps (both PCs of a swap add the same two rounded values, so every PC holds the same bits)
  native_bf16  the model run in BF16 end to end (every activation rounded), for scale (the `--native` mode, scored against the finished float32 run)
Reported: nats a token, the difference from `plain`, KL(plain || variant) per token, how often the top-1 token is the same, FP16 values that overflowed, and the largest exchanged value (the FP16 limit is 65,504).
Routing is each variant's own (a rounded stream may choose other experts: part of the effect).
The weights are read one layer at a time from the safetensors checkpoint (the legacy tensor names of the Granite 4 files are mapped to this transformers' modules), and several texts go through each layer together: the 14 GB of BF16
did not fit in memory next to the other programs (the first version held the model: it paged for an hour and, run twice, died in torch_cpu.dll with an access violation). `PRECISION_RESUME=file` saves the states after every layer and
carries on from them after a crash.
Usage: python -X faulthandler -I exchange-precision-moe.py MODEL_DIR TOKENS "FILE|FILE" ["FILE|FILE" ...]   (a text = files joined by '|')
       python -I exchange-precision-moe.py --native RESUME_FILE MODEL_DIR TOKENS "FILE|FILE" ...   (the BF16 run, scored against the `plain` states a finished run left in RESUME_FILE)
       python -I exchange-precision-moe.py --selftest   (a tiny random model: the layer loop equals the Hugging Face forward, the split in 16 equals the unsplit layer, the checkpoint reading and the resume change nothing)
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.models.granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridDecoderLayer, GraniteMoeHybridRMSNorm

SHARDS = 16
ROUND = {"bf16": torch.bfloat16, "fp16": torch.float16}
MODES = ("plain", "tree32", "star_bf16", "fly_bf16", "star_fp16", "fly_fp16")
state = {"mode": "plain", "overflow": 0, "maxabs": {}, "tag": 0}  # `tag` = which text is running (the largest exchanged values are kept per text)
PERMS = [torch.tensor([i ^ (1 << s) for i in range(SHARDS)]) for s in range(4)]


def rounded(x, fmt):
    r = x.to(ROUND[fmt])
    if fmt == "fp16":
        state["overflow"] += int(torch.isinf(r).sum().item())
    return r.to(torch.float32)


def reduce_parts(parts, mode):
    """parts [..., 16, out] -> [..., out], the sum the way `mode` says."""
    if mode == "tree32":
        for step in range(4):
            parts = parts + parts[..., PERMS[step], :]
        return parts[..., 0, :]
    kind, fmt = mode.split("_")
    if kind == "star":
        return rounded(rounded(parts, fmt).sum(dim=-2), fmt)  # the hub adds in float32 and broadcasts the sum in 16 bits
    if kind == "fly":
        for step in range(4):
            r = rounded(parts, fmt)  # what a PC sends, and what it adds of its own
            parts = r + r[..., PERMS[step], :]
        return parts[..., 0, :]  # every shard holds the same bits
    raise ValueError(mode)


def exchange(parts):
    """The exchange point: records the largest values (in the float32 run of the reordering) and reduces."""
    mode = state["mode"]
    stats = state["maxabs"].setdefault(state["tag"], {"partial": 0.0, "sum": 0.0})
    if mode == "tree32":
        stats["partial"] = max(stats["partial"], parts.abs().max().item())
    out = reduce_parts(parts, mode)
    if mode == "tree32":
        stats["sum"] = max(stats["sum"], out.abs().max().item())
    return out


class RowParallel(torch.nn.Module):
    """A Linear whose input features are split in 16 shards, summed the way `state['mode']` says."""

    def __init__(self, linear):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.out_features, self.in_features = linear.weight.shape
        assert self.in_features % SHARDS == 0

    def forward(self, x):
        if state["mode"] == "plain":
            return F.linear(x, self.weight, self.bias)
        b, s, _ = x.shape
        w = self.weight.reshape(self.out_features, SHARDS, self.in_features // SHARDS)
        parts = torch.einsum("bsci,oci->bsco", x.reshape(b, s, SHARDS, -1), w)
        out = exchange(parts)
        return out if self.bias is None else out + self.bias


def patch_layer(layer):
    if layer.mamba is not None:
        layer.mamba.out_proj = RowParallel(layer.mamba.out_proj)
    else:
        layer.self_attn.o_proj = RowParallel(layer.self_attn.o_proj)


def patch(model):
    for layer in model.model.layers:
        patch_layer(layer)


def moe_exchange(layer, x):
    """The experts' exchange point: each owner's sum of its chosen experts' weighted outputs and its share of the shared expert, reduced."""
    b, s, hdim = x.shape
    flat = x.reshape(-1, hdim)
    n = flat.shape[0]
    moe = layer.block_sparse_moe
    _, weights, index = moe.router(flat)
    experts = moe.experts
    parts = torch.zeros(n * SHARDS, hdim, dtype=flat.dtype)
    for e in index.unique().tolist():
        tok, pos = torch.where(index == e)
        gate, up = F.linear(flat[tok], experts.gate_up_proj[e]).chunk(2, dim=-1)
        out = F.linear(experts.act_fn(gate) * up, experts.down_proj[e]) * weights[tok, pos, None]
        parts.index_add_(0, tok * SHARDS + (e % SHARDS), out)
    parts = parts.view(n, SHARDS, hdim)
    shared = layer.shared_mlp
    gate, up = shared.input_linear(flat).chunk(2, dim=-1)
    act = shared.activation(gate) * up  # [n, shared_intermediate]
    w = shared.output_linear.weight.reshape(hdim, SHARDS, -1)
    parts = parts + torch.einsum("nci,oci->nco", act.reshape(n, SHARDS, -1), w)
    return exchange(parts).view(b, s, hdim)


def layer_forward(layer, h, mask):
    residual = h
    x = layer.input_layernorm(h)
    if layer.mamba is not None:
        y = layer.mamba(hidden_states=x, cache_params=None, attention_mask=mask)
    else:
        y, _ = layer.self_attn(hidden_states=x, attention_mask=mask, past_key_values=None, use_cache=False, position_embeddings=None)
    h = residual + y * layer.residual_multiplier
    residual = h
    x = layer.post_attention_layernorm(h)
    if state["mode"] == "plain":
        out = layer.block_sparse_moe(x) + layer.shared_mlp(x)
    else:
        out = moe_exchange(layer, x)
    return residual + out * layer.residual_multiplier


@torch.no_grad()
def run_variants(model, ids, modes, log=None):
    """The final normed hidden states of every variant: the layers in float32 one at a time, every variant through each."""
    cfg = model.config
    emb = model.model.embed_tokens(ids).to(torch.float32) * cfg.embedding_multiplier
    mask_kwargs = {"config": cfg, "inputs_embeds": emb, "attention_mask": None, "past_key_values": None}
    masks = {"full_attention": create_causal_mask(**mask_kwargs), "linear_attention": create_recurrent_attention_mask(**mask_kwargs)}
    hs = {m: emb.clone() for m in modes}
    overflow = {m: 0 for m in modes}
    for i, layer in enumerate(model.model.layers):
        started = time.time()
        layer.float()  # exact: the weights were BF16
        for m in modes:
            state["mode"], state["overflow"] = m, 0
            hs[m] = layer_forward(layer, hs[m], masks[layer.block_type])
            overflow[m] += state["overflow"]
        layer.to(torch.bfloat16)  # exact back, to keep the memory low
        if log:
            log("layer %d/%d (%s) %.1f s" % (i + 1, len(model.model.layers), layer.block_type, time.time() - started))
    norm = model.model.norm.float()
    return {m: norm(hs[m])[0] for m in modes}, overflow


@torch.no_grad()
def score(h, base_h, head, scaling, ids, chunk=256):
    """nats a token against the next token, KL(plain || this) and top-1 agreement with plain, chunked over the positions."""
    nll = kl = same = 0.0
    n = h.shape[0] - 1
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        lp = F.log_softmax((h[lo:hi] @ head.T) / scaling, dim=-1)
        l0 = F.log_softmax((base_h[lo:hi] @ head.T) / scaling, dim=-1)
        nll += -lp.gather(1, ids[0, lo + 1 : hi + 1, None]).sum().item()
        kl += (l0.exp() * (l0 - lp)).sum().item()
        same += (lp.argmax(-1) == l0.argmax(-1)).sum().item()
    return nll / n, kl / n, same / n


def evaluate(model, ids, modes, log=None, native=True, report=None):
    """The variants' scores; `report(results)` is called as soon as they are known (the first version printed them only after the optional BF16 run, which ran out of memory and lost 35 minutes of results)."""
    head = model.lm_head.weight.detach().to(torch.float32)
    scaling = float(model.config.logits_scaling)
    started = time.time()
    finals, overflow = run_variants(model, ids, modes, log)
    results = {}
    base_h = finals["plain"]
    for m in modes:
        nats, kl, same = score(finals[m], base_h, head, scaling, ids)
        results[m] = {"nats": nats, "kl": kl, "top1_same": same, "overflow": overflow[m]}
    results["_seconds"] = round(time.time() - started, 1)
    results["_max_exchanged"] = dict(state["maxabs"].get(0, {"partial": 0.0, "sum": 0.0}))
    if report:
        report(results)
    del finals
    if native:
        import gc

        gc.collect()
        state["mode"] = "plain"
        started = time.time()
        try:
            h = model.model(input_ids=ids).last_hidden_state[0].to(torch.float32)  # the whole model in BF16, as Hugging Face runs it
            nats, kl, same = score(h, base_h, head, scaling, ids)
            results["native_bf16"] = {"nats": nats, "kl": kl, "top1_same": same, "overflow": 0, "seconds": round(time.time() - started, 1)}
        except (RuntimeError, MemoryError) as e:  # a 14 GB model plus the BF16 forward may not fit next to the other programs
            results["native_bf16"] = {"error": str(e)[:120]}
    return results


class Checkpoint:
    """Tensors read one at a time from a safetensors checkpoint (one file, or shards with an index)."""

    def __init__(self, model_dir):
        self.dir = model_dir
        index = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                self.where = json.load(f)["weight_map"]
        else:
            with safe_open(os.path.join(model_dir, "model.safetensors"), framework="pt") as f:
                self.where = {k: "model.safetensors" for k in f.keys()}
        self.files = {}

    def has(self, name):
        return name in self.where

    def get(self, name):
        file = self.where[name]
        if file not in self.files:
            self.files[file] = safe_open(os.path.join(self.dir, file), framework="pt")
        return self.files[file].get_tensor(name)


# the names the Granite 4 checkpoints use for the experts and the router, against the names of the module in this version of transformers
LEGACY = {
    "block_sparse_moe.experts.gate_up_proj": "block_sparse_moe.input_linear.weight",
    "block_sparse_moe.experts.down_proj": "block_sparse_moe.output_linear.weight",
    "block_sparse_moe.router.weight": "block_sparse_moe.router.layer.weight",
}


def load_layer(ckpt, cfg, i):
    """Layer `i` in float32 from the checkpoint (BF16 values upcast exactly): the model is never in memory as a whole (14 GB of BF16 did not fit next to the other programs: the machine paged for an hour)."""
    layer = GraniteMoeHybridDecoderLayer(cfg, i)
    sd = {}
    for name in layer.state_dict():
        full = "model.layers.%d.%s" % (i, name)
        if not ckpt.has(full):
            full = "model.layers.%d.%s" % (i, LEGACY[name])
        sd[name] = ckpt.get(full).to(torch.float32)
    layer.load_state_dict(sd, strict=True)
    return layer.eval()


@torch.no_grad()
def run_streaming(model_dir, id_list, modes, log=None, resume_path=None):
    """Like run_variants, for several texts at once, reading each layer from the checkpoint once for all of them. Returns the final normed states {(text, mode): [T, hidden]}, the FP16 overflow counts, the output head and the config.
    With `resume_path` the states are saved after every layer and a run that finds them carries on from there (the torch_cpu library crashed twice with an access violation, in two runs of 30 minutes: a crash now costs a layer)."""
    cfg = AutoConfig.from_pretrained(model_dir)
    cfg._attn_implementation = "sdpa"
    ckpt = Checkpoint(model_dir)
    assert cfg.tie_word_embeddings, "this script reads the tied embeddings as the output head"
    embed = ckpt.get("model.embed_tokens.weight").to(torch.float32)  # [vocab, hidden], also the head
    hs, masks = {}, {}
    for t, ids in enumerate(id_list):
        emb = embed[ids] * cfg.embedding_multiplier
        kw = {"config": cfg, "inputs_embeds": emb, "attention_mask": None, "past_key_values": None}
        masks[t] = {"full_attention": create_causal_mask(**kw), "linear_attention": create_recurrent_attention_mask(**kw)}
        for m in modes:
            hs[(t, m)] = emb.clone()
    overflow = {(t, m): 0 for t in range(len(id_list)) for m in modes}
    start_layer = 0
    if resume_path and os.path.exists(resume_path):
        saved = torch.load(resume_path, weights_only=False)
        if saved["modes"] == list(modes) and len(saved["ids"]) == len(id_list) and all(torch.equal(a, b) for a, b in zip(saved["ids"], id_list)):
            hs, overflow, start_layer = saved["hs"], saved["overflow"], saved["layer"]
            state["maxabs"] = saved["maxabs"]
            if log:
                log("resumed after layer %d" % start_layer)
    for i in range(start_layer, cfg.num_hidden_layers):
        started = time.time()
        layer = load_layer(ckpt, cfg, i)
        kind = layer.block_type
        patch_layer(layer)
        for t in range(len(id_list)):
            state["tag"] = t
            for m in modes:
                state["mode"], state["overflow"] = m, 0
                hs[(t, m)] = layer_forward(layer, hs[(t, m)], masks[t][kind])
                overflow[(t, m)] += state["overflow"]
        del layer
        if resume_path:
            torch.save({"layer": i + 1, "hs": hs, "overflow": overflow, "maxabs": state["maxabs"], "modes": list(modes), "ids": list(id_list)}, resume_path + ".tmp")
            os.replace(resume_path + ".tmp", resume_path)
        if log:
            log("layer %d/%d (%s) %.1f s" % (i + 1, cfg.num_hidden_layers, kind, time.time() - started))
    norm = GraniteMoeHybridRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight.data = ckpt.get("model.norm.weight").to(torch.float32)
    return {k: norm(v)[0] for k, v in hs.items()}, overflow, embed, cfg


def evaluate_streaming(model_dir, id_list, modes, log=None, report=None, resume_path=None):
    """The scores of every variant for every text; `report(text index, results)` as soon as a text's are known."""
    started = time.time()
    finals, overflow, head, cfg = run_streaming(model_dir, id_list, modes, log, resume_path)
    scaling = float(cfg.logits_scaling)
    out = []
    for t, ids in enumerate(id_list):
        base_h = finals[(t, "plain")]
        results = {}
        for m in modes:
            nats, kl, same = score(finals[(t, m)], base_h, head, scaling, ids)
            results[m] = {"nats": nats, "kl": kl, "top1_same": same, "overflow": overflow[(t, m)]}
        results["_seconds"] = round(time.time() - started, 1)
        results["_max_exchanged"] = dict(state["maxabs"].get(t, {"partial": 0.0, "sum": 0.0}))
        out.append(results)
        if report:
            report(t, results)
    return out


@torch.no_grad()
def run_native_bf16(model_dir, id_list, log=None):
    """The model's own BF16 run (every activation rounded to BF16, as Hugging Face runs it in BF16 and as the model's makers' reference does), layer by layer from the checkpoint, for scale: what a rounding of 16 bits
    does to the model anywhere else. Returns the final normed states {text: [T, hidden] float32} and the config."""
    cfg = AutoConfig.from_pretrained(model_dir)
    cfg._attn_implementation = "sdpa"
    ckpt = Checkpoint(model_dir)
    embed = ckpt.get("model.embed_tokens.weight")  # BF16
    hs, masks = {}, {}
    for t, ids in enumerate(id_list):
        emb = embed[ids] * cfg.embedding_multiplier
        kw = {"config": cfg, "inputs_embeds": emb, "attention_mask": None, "past_key_values": None}
        masks[t] = {"full_attention": create_causal_mask(**kw), "linear_attention": create_recurrent_attention_mask(**kw)}
        hs[t] = emb
    state["mode"] = "plain"
    for i in range(cfg.num_hidden_layers):
        started = time.time()
        layer = GraniteMoeHybridDecoderLayer(cfg, i).to(torch.bfloat16)
        sd = {}
        for name in layer.state_dict():
            full = "model.layers.%d.%s" % (i, name)
            if not ckpt.has(full):
                full = "model.layers.%d.%s" % (i, LEGACY[name])
            sd[name] = ckpt.get(full)
        layer.load_state_dict(sd, strict=True)
        layer.eval()
        for t in range(len(id_list)):
            hs[t] = layer_forward(layer, hs[t], masks[t][layer.block_type])
        if log:
            log("native layer %d/%d (%s) %.1f s" % (i + 1, cfg.num_hidden_layers, layer.block_type, time.time() - started))
        del layer
    norm = GraniteMoeHybridRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(torch.bfloat16)
    norm.weight.data = ckpt.get("model.norm.weight")
    return {t: norm(h)[0].to(torch.float32) for t, h in hs.items()}, cfg, embed.to(torch.float32)


def native_against(model_dir, id_list, resume_path, log=None, report=None):
    """Scores the BF16 run against the `plain` float32 states saved at the end of a streaming run."""
    saved = torch.load(resume_path, weights_only=False)
    assert saved["layer"] == 40 or saved["layer"] >= 1, "no finished run to compare with"
    finals, cfg, head = run_native_bf16(model_dir, id_list, log)
    ckpt = Checkpoint(model_dir)
    norm = GraniteMoeHybridRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight.data = ckpt.get("model.norm.weight").to(torch.float32)
    scaling = float(cfg.logits_scaling)
    out = []
    for t, ids in enumerate(id_list):
        base_h = norm(saved["hs"][(t, "plain")])[0]
        nats, kl, same = score(finals[t], base_h, head, scaling, ids)
        nats0, _, _ = score(base_h, base_h, head, scaling, ids)
        r = {"nats": nats, "kl": kl, "top1_same": same, "plain_nats": nats0}
        out.append(r)
        if report:
            report(t, r)
    return out


def table(results):
    base = results["plain"]["nats"]
    lines = ["%-12s %10s %12s %12s %10s %9s" % ("variant", "nats/token", "vs plain", "KL(plain||v)", "top-1 same", "overflow")]
    for mode, r in results.items():
        if mode.startswith("_") or "error" in r:
            continue
        lines.append("%-12s %10.4f %+12.4f %12.5f %9.1f%% %9d" % (mode, r["nats"], r["nats"] - base, r["kl"], 100 * r["top1_same"], r["overflow"]))
    return "\n".join(lines)


def selftest():
    """A tiny random model: my layer loop with the split in 16 must agree with the Hugging Face forward (plain) and the tree32 variant must agree with plain up to the order of the float32 additions."""
    from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM

    torch.manual_seed(0)
    cfg = GraniteMoeHybridConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=4, layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention"],
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=32, shared_intermediate_size=64, num_local_experts=32, num_experts_per_tok=4,
        mamba_n_heads=16, mamba_d_state=16, mamba_expand=2, mamba_chunk_size=64, position_embedding_type="nope", initializer_range=0.3,
        embedding_multiplier=3.0, residual_multiplier=0.5, attention_multiplier=0.1, logits_scaling=2.0, max_position_embeddings=256, tie_word_embeddings=True,
    )
    import copy

    model = GraniteMoeHybridForCausalLM(cfg).to(torch.bfloat16).eval()
    reference_model = copy.deepcopy(model).to(torch.float32).eval()  # the same weights (the BF16 values), the Hugging Face forward in float32
    patch(model)
    ids = torch.randint(0, 512, (1, 192))
    with torch.no_grad():
        ref = reference_model.model(input_ids=ids).last_hidden_state[0]
    results = evaluate(model, ids, MODES, native=False)
    finals, _ = run_variants(model, ids, MODES)
    print(table(results))
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    plain_vs_hf = rel(finals["plain"], ref)
    tree_vs_plain = rel(finals["tree32"], finals["plain"])
    print("plain (my layer loop) vs the Hugging Face float32 forward of the same weights: relative difference %.2e (expect 1e-6 or less)" % plain_vs_hf)
    assert plain_vs_hf < 1e-5, "my layer loop does not reproduce the Hugging Face forward"
    print("tree32 vs plain (reordering of float32 additions): relative difference %.2e (expect about 1e-6 or less)" % tree_vs_plain)
    for m in ("star_bf16", "fly_bf16", "star_fp16", "fly_fp16"):
        print("%s vs plain: relative difference %.2e" % (m, rel(finals[m], finals["plain"])))
    assert tree_vs_plain < 1e-4, "the split in 16 does not reproduce the unsplit layer"
    # the layer-by-layer reading of a saved checkpoint gives the same states as the model in memory, for two texts at once
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        reference_model.to(torch.bfloat16).save_pretrained(tmp)  # the same BF16 values
        ids2 = torch.randint(0, 512, (1, 160))
        finals_s, _, _, _ = run_streaming(tmp, [ids, ids2], MODES)
        for m in MODES:
            d = rel(finals_s[(0, m)], finals[m])
            print("streaming from a checkpoint vs in memory, %s: relative difference %.2e" % (m, d))
            assert d < 1e-5, "reading the layers from the checkpoint changed the result (%s)" % m
        finals_in_memory2, _ = run_variants(model, ids2, MODES)
        assert all(rel(finals_s[(1, m)], finals_in_memory2[m]) < 1e-5 for m in MODES), "the second text differs"
        # saving the states after every layer and carrying on from them gives the very same result
        resume = os.path.join(tmp, "resume.pt")
        first, _, _, _ = run_streaming(tmp, [ids, ids2], MODES, resume_path=resume)
        again, _, _, _ = run_streaming(tmp, [ids, ids2], MODES, resume_path=resume, log=lambda s: print("  " + s))
        assert all(torch.equal(first[k], again[k]) for k in first), "a resumed run differs"
        for k in first:
            assert torch.equal(first[k], finals_s[k]), "saving the states changed the result"
    assert rel(finals["fly_fp16"], finals["plain"]) < rel(finals["fly_bf16"], finals["plain"]), "FP16 should be closer than BF16 on values of ordinary size"
    print("selftest ok")


def main():
    if sys.argv[1] == "--selftest":
        selftest()
        return
    native_resume = None
    if sys.argv[1] == "--native":  # the BF16 run of the model for scale, scored against a finished streaming run saved at RESUME
        native_resume = sys.argv[2]
        del sys.argv[1:3]
    model_dir, tokens, specs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]  # a text = files joined by '|'
    tok = AutoTokenizer.from_pretrained(model_dir)
    id_list, names = [], []
    for spec in specs:
        files = spec.split("|")
        text = "".join(open(f, encoding="utf-8", errors="replace").read() + "\n" for f in files)
        ids = tok(text, return_tensors="pt").input_ids[:, :tokens]
        id_list.append(ids)
        names.append([f.replace("\\", "/").rsplit("/", 1)[-1] for f in files])
        print(json.dumps({"text": len(names) - 1, "files": names[-1], "tokens": int(ids.shape[1])}), flush=True)

    if native_resume:
        def native_report(t, r):
            print("== text %d: %s" % (t, " + ".join(names[t])), flush=True)
            print(json.dumps({"text": t, "native_bf16": r}), flush=True)
            print("native_bf16  %.4f nats/token (plain %.4f, %+.4f), KL(plain||native) %.5f, top-1 same %.1f%%" % (r["nats"], r["plain_nats"], r["nats"] - r["plain_nats"], r["kl"], 100 * r["top1_same"]), flush=True)

        native_against(model_dir, id_list, native_resume, log=lambda s: print(s, flush=True), report=native_report)
        return

    def report(t, r):
        print("== text %d: %s" % (t, " + ".join(names[t])), flush=True)
        print(json.dumps({"text": t, **r}), flush=True)
        print(table(r), flush=True)
        print("largest exchanged value (float32 reordering run): partial %.1f, sum %.1f (FP16 limit 65504)" % (r["_max_exchanged"]["partial"], r["_max_exchanged"]["sum"]), flush=True)

    # the weights are read layer by layer from the checkpoint; the BF16 run of the whole model (for scale, as in PERF-184) is not done here: it needs the 14 GB in memory
    evaluate_streaming(model_dir, id_list, MODES, log=lambda s: print(s, flush=True), report=report, resume_path=os.environ.get("PRECISION_RESUME"))


if __name__ == "__main__":
    main()
