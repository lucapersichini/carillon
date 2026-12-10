"""Development-only oracle for ADR 0098, step 3: layer 0 of the real Qwen/Qwen3-30B-A3B on the tokens of a real sentence.

Reads from Hugging Face, by byte range and at the pinned revision, only what layer 0 needs for these tokens: the config and the tokenizer, the
embedding rows of the tokens, the attention matrices, norms and router of layer 0, and the experts that the router of layer 0 chooses (found
first with the reference and the router alone). The reference is the `transformers` decoder layer on those tensors (float32, eager
attention). The tensors are written back as small safetensors files in the published names (attention.safetensors, one file per expert,
the selected embedding rows) for `compare-qwen3-layer` (crates/mesh-model/examples), with the digests of everything written and a ledger of
every byte range read. Hugging Face gives no digest of a byte range: the trust is in the pinned revision and TLS; this is not a loader.

Needs `torch`, `transformers`, `tokenizers` and `safetensors` (an ignored local environment) and network access to huggingface.co.
"""
import argparse
import hashlib
import json
import math
import struct
import time
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeModel

MODEL = "Qwen/Qwen3-30B-A3B"
REVISION = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
SHARD = "model-00001-of-00016.safetensors"
SENTENCE = "The capital of France is Paris. The capital of Italy is"
LAYER = "model.layers.0."

ledger = []


def fetch(name, start=None, end=None):
    """The bytes of a file (or of the inclusive range start..end), with three tries; every read goes in the ledger."""
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + name, headers=headers), timeout=120) as response:
                data = response.read()
            if start is not None and (response.status != 206 or len(data) != end - start + 1):
                raise IOError(f"range {start}-{end} of {name}: status {response.status}, {len(data)} bytes")
            ledger.append(dict(file=name, start=start, end=end, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
            return data
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 + attempt * 3)


class Shard:
    def __init__(self, name):
        self.name = name
        size = struct.unpack("<Q", fetch(name, 0, 7))[0]
        if not 2 <= size <= 1024 ** 2:
            raise ValueError("header bound")
        self.header = json.loads(fetch(name, 8, 8 + size - 1))
        self.base = 8 + size

    def tensor(self, tensor_name, rows=None):
        v = self.header[tensor_name]
        if v["dtype"] != "BF16":
            raise ValueError("not BF16: " + tensor_name)
        a, b = v["data_offsets"]
        shape = v["shape"]
        if b - a != math.prod(shape) * 2:
            raise ValueError("layout: " + tensor_name)
        if rows is None:
            raw = fetch(self.name, self.base + a, self.base + b - 1)
            return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape)
        width = shape[1] * 2
        raw = b"".join(fetch(self.name, self.base + a + r * width, self.base + a + (r + 1) * width - 1) for r in rows)
        return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(len(rows), shape[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()

    config_bytes = fetch("config.json")
    (out / "config.json").write_bytes(config_bytes)
    published = json.loads(config_bytes)
    tokenizer = Tokenizer.from_str(fetch("tokenizer.json").decode())
    tokens = tokenizer.encode(SENTENCE).ids
    shard = Shard(SHARD)

    # Only the layer is built: one layer, a vocabulary the size of the sentence (the embeddings are given), everything else as published.
    config = Qwen3MoeConfig(**{**published, "num_hidden_layers": 1, "vocab_size": 8, "use_cache": False, "architectures": None})
    model = Qwen3MoeModel(config).eval().to(torch.float32)
    if config.rope_parameters["rope_theta"] != published["rope_theta"]:
        raise SystemExit("the library did not take the rotary base of the config")
    layer = model.layers[0]
    names = [f"{LAYER}input_layernorm.weight", f"{LAYER}post_attention_layernorm.weight", f"{LAYER}self_attn.q_norm.weight", f"{LAYER}self_attn.k_norm.weight",
             *[f"{LAYER}self_attn.{k}_proj.weight" for k in "qkvo"], f"{LAYER}mlp.gate.weight"]
    fixed = {n: shard.tensor(n) for n in names}
    embeddings = shard.tensor("model.embed_tokens.weight", rows=tokens)
    parameters = dict(layer.named_parameters())
    with torch.no_grad():
        for n, t in fixed.items():
            parameters[n.removeprefix(LAYER)].copy_(t.to(torch.float32))
        layer.mlp.experts.gate_up_proj.zero_()
        layer.mlp.experts.down_proj.zero_()
    inputs = embeddings.to(torch.float32).unsqueeze(0)

    # First pass: the router alone decides which experts are needed (it depends on the attention, not on the experts).
    routes = []
    hook = layer.mlp.gate.register_forward_hook(lambda m, i, o: routes.append((o[0].detach().clone(), o[2].detach().clone())))
    with torch.no_grad():
        model(inputs_embeds=inputs)
    hook.remove()
    logits, chosen = routes[0]
    needed = sorted(set(chosen.flatten().tolist()))
    probabilities = torch.softmax(logits.float(), dim=-1).sort(dim=-1, descending=True).values
    gap_8_9 = (probabilities[:, 7] - probabilities[:, 8]).min().item()

    inner = published["moe_intermediate_size"]
    experts = {}
    for count, e in enumerate(needed):
        p = f"{LAYER}mlp.experts.{e}."
        experts[e] = {k: shard.tensor(f"{p}{k}_proj.weight") for k in ("gate", "up", "down")}
        if count % 10 == 9:
            print(f"experts {count + 1}/{len(needed)}, {sum(x['bytes'] for x in ledger) / 1e6:.0f} MB read", flush=True)
    with torch.no_grad():
        for e, t in experts.items():
            layer.mlp.experts.gate_up_proj[e, :inner] = t["gate"].to(torch.float32)
            layer.mlp.experts.gate_up_proj[e, inner:] = t["up"].to(torch.float32)
            layer.mlp.experts.down_proj[e] = t["down"].to(torch.float32)

    # Second pass: the layer's output with the real experts.
    produced = []
    hook = layer.register_forward_hook(lambda m, i, o: produced.append((o[0] if isinstance(o, tuple) else o).detach().clone()))
    final = []
    gate_hook = layer.mlp.gate.register_forward_hook(lambda m, i, o: final.append(o[2].detach().clone()))
    with torch.no_grad():
        model(inputs_embeds=inputs)
    hook.remove()
    gate_hook.remove()
    output = produced[0][0]
    routes_final = [sorted(r) for r in final[0].tolist()]
    if routes_final != [sorted(r) for r in chosen.tolist()]:
        raise SystemExit("the router chose differently in the second pass")

    # What the engine reads: the same tensors under the published names.
    save_file(fixed, str(out / "attention.safetensors"), metadata={"format": "pt"})
    save_file({"selected_rows": embeddings.contiguous()}, str(out / "embeddings.safetensors"), metadata={"format": "pt"})
    for e, t in experts.items():
        save_file({f"{LAYER}mlp.experts.{e}.{k}_proj.weight": v for k, v in t.items()}, str(out / f"expert-{e}.safetensors"), metadata={"format": "pt"})
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.safetensors"))}
    import transformers
    total = sum(x["bytes"] for x in ledger)
    (out / "reference.json").write_text(json.dumps(dict(
        schema="qwen3-layer-oracle-v1", model=MODEL, revision=REVISION, license="Apache-2.0", sentence=SENTENCE, tokens=tokens,
        tokens_text=[tokenizer.decode([t]) for t in tokens], experts=needed, routes=routes_final, output=output.tolist(),
        max_abs_output=float(output.abs().max()), gap_between_8th_and_9th_probability_min=gap_8_9, files=digests,
        ledger=ledger, bytes_read=total, torch=torch.__version__, transformers=transformers.__version__)))
    print(json.dumps(dict(tokens=len(tokens), experts=len(needed), bytes_read=total, requests=len(ledger), seconds=round(time.monotonic() - start, 1),
                          max_abs_output=float(output.abs().max()), gap_8_9_min=gap_8_9, finite=bool(torch.isfinite(output).all()))))


if __name__ == "__main__":
    main()
