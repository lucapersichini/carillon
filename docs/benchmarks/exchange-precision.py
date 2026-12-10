"""What rounding the exchanged partial sums to 16 bits costs a model, in nats a token (PERF-184).

A tensor-parallel ring splits the two output projections of every layer (attention o_proj, MLP down_proj) over 16 PCs by their input features; each PC computes a partial sum of the layer's output and the PCs add
their partials by exchange. Today the exchanged numbers are 32-bit floats. This script runs a small dense model (Qwen3-0.6B, activations in float32 as the engine's are, weights upcast exactly from their BF16 values)
and rounds what is exchanged to BF16 or FP16, in the order of the exchange:
  plain      the model's own float32 arithmetic, no split (the reference of this script)
  tree32     the split in 16, partials in float32 added in the order of a butterfly (balanced tree): the effect of the reordering alone
  star_bf16  a hub: every PC's partial rounded to BF16 once, added in float32 at the hub, the sum rounded to BF16 once for the broadcast
  star_fp16  the same with FP16
  fly_bf16   a butterfly: in each of the 4 steps the running sum of a PC is rounded to BF16 before it is swapped and added (both PCs add the same two rounded values, so every PC holds the same bits)
  fly_fp16   the same with FP16 (a value above 65,504 becomes infinity: the count of such values is reported)
  native_bf16  the Hugging Face model run in BF16 end to end (every activation rounded to BF16): what the reference implementation does anyway, for scale
Reported for every variant: mean nats a token, the difference from `plain`, the mean KL(plain || variant) per token, and how often the top-1 token is the same as `plain`.
Usage: python -I exchange_precision.py MODEL_DIR TOKENS TEXTFILE [TEXTFILE ...]
"""
import json
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SHARDS = 16
ROUND = {"bf16": torch.bfloat16, "fp16": torch.float16}
state = {"mode": "plain", "overflow": 0}


def rounded(x, fmt):
    r = x.to(ROUND[fmt])
    if fmt == "fp16":
        state["overflow"] += int(torch.isinf(r).sum().item())
    return r.to(torch.float32)


def partner_permutation(step):
    return torch.tensor([i ^ (1 << step) for i in range(SHARDS)])


class RowParallel(torch.nn.Module):
    """A Linear without bias whose input features are split in 16 shards, summed the way `state['mode']` says."""

    def __init__(self, linear):
        super().__init__()
        assert linear.bias is None
        self.weight = linear.weight
        self.out_features, self.in_features = linear.weight.shape
        assert self.in_features % SHARDS == 0
        self.w = linear.weight.reshape(self.out_features, SHARDS, self.in_features // SHARDS)
        self.perms = [partner_permutation(s) for s in range(4)]

    def forward(self, x):
        mode = state["mode"]
        if mode == "plain":
            return F.linear(x, self.weight)
        b, s, _ = x.shape
        parts = torch.einsum("bsci,oci->bsco", x.reshape(b, s, SHARDS, -1), self.w)  # [b, s, 16 shards, out]
        if mode == "tree32":
            return self.tree(parts)
        kind, fmt = mode.split("_")
        if kind == "star":
            total = rounded(parts, fmt).sum(dim=2)  # the hub adds in float32 ...
            return rounded(total, fmt)  # ... and broadcasts the sum in 16 bits
        if kind == "fly":
            for step in range(4):
                r = rounded(parts, fmt)  # what a PC sends, and what it adds of its own
                parts = r + r[:, :, self.perms[step], :]
            return parts[:, :, 0, :]  # every shard holds the same bits; the last sum is not sent
        raise ValueError(mode)

    def tree(self, parts):
        for step in range(4):
            parts = parts + parts[:, :, self.perms[step], :]
        return parts[:, :, 0, :]


def patch(model):
    for layer in model.model.layers:
        layer.self_attn.o_proj = RowParallel(layer.self_attn.o_proj)
        layer.mlp.down_proj = RowParallel(layer.mlp.down_proj)


@torch.no_grad()
def hidden(model, ids):
    return model.model(input_ids=ids).last_hidden_state[0].to(torch.float32)


@torch.no_grad()
def score(h, base_h, head, ids, chunk=256):
    """nats a token against the next token, KL(plain || this) and top-1 agreement with plain, chunked over the positions (the logits of 2,048 tokens would not fit)."""
    nll = kl = same = 0.0
    n = h.shape[0] - 1
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        lp = F.log_softmax(h[lo:hi] @ head.T, dim=-1)
        l0 = F.log_softmax(base_h[lo:hi] @ head.T, dim=-1)
        nll += -lp.gather(1, ids[0, lo + 1 : hi + 1, None]).sum().item()
        kl += (l0.exp() * (l0 - lp)).sum().item()
        same += (lp.argmax(-1) == l0.argmax(-1)).sum().item()
    return nll / n, kl / n, same / n


def main():
    model_dir, tokens, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    tok = AutoTokenizer.from_pretrained(model_dir)
    text = "".join(open(f, encoding="utf-8", errors="replace").read() + "\n" for f in files)
    ids = tok(text, return_tensors="pt").input_ids[:, :tokens]
    print(json.dumps({"files": [f.rsplit("\\", 1)[-1] for f in files], "tokens": int(ids.shape[1])}), flush=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
    model.eval()
    head = model.lm_head.weight.detach().to(torch.float32)
    patch(model)
    results = {}
    base_h = None
    for mode in ("plain", "tree32", "star_bf16", "fly_bf16", "star_fp16", "fly_fp16"):
        state["mode"], state["overflow"] = mode, 0
        started = time.time()
        h = hidden(model, ids)
        if base_h is None:
            base_h = h
        nats, kl, same = score(h, base_h, head, ids)
        results[mode] = {"nats": nats, "kl": kl, "top1_same": same, "overflow": state["overflow"], "seconds": round(time.time() - started, 1)}
        print(json.dumps({mode: results[mode]}), flush=True)
    del model
    native = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    native.eval()
    started = time.time()
    h = hidden(native, ids)
    nats, kl, same = score(h, base_h, head, ids)
    results["native_bf16"] = {"nats": nats, "kl": kl, "top1_same": same, "overflow": 0, "seconds": round(time.time() - started, 1)}
    print(json.dumps({"native_bf16": results["native_bf16"]}), flush=True)
    base = results["plain"]["nats"]
    print("\n%-12s %10s %12s %12s %10s %9s" % ("variant", "nats/token", "vs plain", "KL(plain||v)", "top-1 same", "overflow"))
    for mode, r in results.items():
        print("%-12s %10.4f %+12.4f %12.5f %9.1f%% %9d" % (mode, r["nats"], r["nats"] - base, r["kl"], 100 * r["top1_same"], r["overflow"]))


if __name__ == "__main__":
    main()
