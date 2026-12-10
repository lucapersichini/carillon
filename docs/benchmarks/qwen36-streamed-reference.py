"""ALL layers of the REAL Qwen3.6-35B-A3B against transformers' own code, streamed one layer at a time (roadmap R6): what `crates/mesh-model/examples/qwen36-real-check.rs` is checked against on the whole checkpoint.

The whole model in float32 would be about 140 GB. Here one layer at a time is built from transformers' own classes (`Qwen3_5MoeForCausalLM` with ONE layer of the real type and the real sizes, float32, the real weights of that layer
read from the checkpoint's shards) and run on the float32 output of the layer before it, so the chain is the real model's, layer after layer, from the real embedding rows of the prompt to the real output head: the same
operations on the same numbers as the whole model run in one piece (the rehearsal flag `--also-whole` runs the whole model of a small checkpoint too and says the largest difference). The reads of the cached kind (the first PREFILL tokens at
once, then one at a time, with a cache of its own per layer, each layer taking the chunks the layer before gave) give `cached_logits`.

Written to OUT_DIR:
  reference.safetensors   `ids`, `real_ids` (the prompt), `prefill`, `emb`, `mix.N`, `h.N`, `route.N`, `route_weight.N` for every layer, `final`, `logits`, `cached_logits`: the keys of `qwen36-real-layers-reference.py`
  meta.json               the versions, the prompt, the seconds of each layer, the experts asked in each layer, the largest gap of the cached read against the whole read

Usage: python -I qwen36-streamed-reference.py CHECKPOINT_DIR OUT_DIR [--ids 727,73111,...] [--prefill 12] [--threads N] [--also-whole]
  CHECKPOINT_DIR   the pinned checkpoint (`config.json` and the shards; the index file is not needed: the keys are read from the shards' headers when it is missing)
  --ids            the prompt's token ids (default: the 16 tokens of the Fibonacci function that the two-layer check of 2026-12-06 used)
Needs torch (CPU), transformers with `qwen3_5_moe`, safetensors; the real run used torch 2.15.0 and transformers 5.24.1 in Python 3.13.
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

P = "model.language_model."
IDS = [727, 73111, 1393, 1590, 198, 262, 413, 307, 361, 220, 17, 25, 198, 285, 460, 307]  # TEXT of `qwen36-real-layers-reference.py` through the Qwen3.6 tokenizer
TINY_VOCAB = 16  # the per-layer model's own embedding and head are never used


def main():
    args = sys.argv[1:]
    ids, prefill, threads, also_whole = list(IDS), 12, os.cpu_count() or 4, False
    for flag in ("--ids", "--prefill", "--threads"):
        if flag in args:
            at = args.index(flag)
            value = args[at + 1]
            del args[at:at + 2]
            if flag == "--ids":
                ids = [int(x) for x in value.split(",")]
            elif flag == "--prefill":
                prefill = int(value)
            else:
                threads = int(value)
    if "--also-whole" in args:
        args.remove("--also-whole")
        also_whole = True
    if len(args) != 2:
        raise SystemExit(__doc__)
    ckpt, out = Path(args[0]), Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    for var, value in dict(HF_HOME=out / ".hf", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false").items():
        os.environ[var] = str(value)
    import torch
    import transformers
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    torch.set_num_threads(threads)
    T = len(ids)
    assert 1 <= prefill < T, (prefill, T)
    config = json.loads((ckpt / "config.json").read_text())
    text = dict(config["text_config"])
    types, layers = list(text["layer_types"]), int(text["num_hidden_layers"])
    assert len(types) == layers, (len(types), layers)
    assert all(0 <= i < text["vocab_size"] for i in ids), "a token id is outside the checkpoint's vocabulary"
    opened = {}
    index = ckpt / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
    else:  # the cloud kit's manifest holds the shards and `config.json` only: the keys are read from the shards' headers
        weight_map = {}
        for shard in sorted(ckpt.glob("*.safetensors")):
            opened[shard.name] = safe_open(str(shard), framework="pt")
            weight_map.update({name: shard.name for name in opened[shard.name].keys()})

    def get(name):
        shard = weight_map[name]
        if shard not in opened:
            opened[shard] = safe_open(str(ckpt / shard), framework="pt")
        return opened[shard].get_tensor(name)

    def get_rows(name, rows):
        shard = weight_map[name]
        if shard not in opened:
            opened[shard] = safe_open(str(ckpt / shard), framework="pt")
        part = opened[shard].get_slice(name)
        return torch.cat([part[r:r + 1] for r in rows]).float()

    def one_layer_model(k):
        """Transformers' own model with ONE layer of the real type k and the real weights of layer k (and the real final norm): float32."""
        one = dict(text)
        one.update(num_hidden_layers=1, layer_types=[types[k]], vocab_size=TINY_VOCAB)
        cfg = Qwen3_5MoeTextConfig(**{key: v for key, v in one.items() if key != "model_type"})
        torch.manual_seed(1)
        model = Qwen3_5MoeForCausalLM(cfg).float().eval()
        prefix = P + "layers.%d." % k
        sd = {"model.layers.0." + name[len(prefix):]: get(name).float() for name in weight_map if name.startswith(prefix)}
        sd["model.norm.weight"] = get(P + "norm.weight").float()
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        assert set(missing) <= {"model.embed_tokens.weight", "lm_head.weight"}, missing
        return model

    def flat(o):
        return (o[0] if isinstance(o, tuple) else o).detach().reshape(-1, text["hidden_size"]).clone()

    started = time.time()
    emb = get_rows(P + "embed_tokens.weight", ids)
    x = emb.clone()
    chunk_sizes = [prefill] + [1] * (T - prefill)
    chunks = list(torch.split(emb, chunk_sizes))  # the cached read's inputs to layer 0
    reference = {"ids": torch.tensor(ids, dtype=torch.int32), "real_ids": torch.tensor(ids, dtype=torch.int32), "prefill": torch.tensor([prefill], dtype=torch.int32), "emb": emb.contiguous()}
    asked, seconds, finals = [], [], None
    for k in range(layers):
        t0 = time.time()
        model = one_layer_model(k)
        inner, layer = model.model, model.model.layers[0]
        mixer = layer.linear_attn if layer.block_type == "linear_attention" else layer.self_attn
        got = {}

        def routed(m, a, o):  # a hook that returns something replaces the output: this one returns nothing
            got["route"], got["route_weight"] = o[2].detach().to(torch.int32).clone(), o[1].detach().float().clone()

        handles = [
            mixer.register_forward_hook(lambda m, a, o: got.__setitem__("mix", flat(o))),
            layer.register_forward_hook(lambda m, a, o: got.__setitem__("h", flat(o))),
            layer.mlp.gate.register_forward_hook(routed),
            inner.norm.register_forward_hook(lambda m, a, o: got.__setitem__("final", flat(o))),
        ]
        with torch.no_grad():
            inner(inputs_embeds=x[None], use_cache=False)
        for h in handles:
            h.remove()
        reference["mix.%d" % k] = got["mix"].contiguous()
        reference["h.%d" % k] = got["h"].contiguous()
        reference["route.%d" % k] = got["route"].contiguous()
        reference["route_weight.%d" % k] = got["route_weight"].contiguous()
        asked.append(len(set(got["route"].reshape(-1).tolist())))
        x = got["h"]
        # the cached read: this layer's own cache, the chunks the layer before gave
        cache, outs, norms = DynamicCache(config=model.config), [], []
        handles = [layer.register_forward_hook(lambda m, a, o: outs.append(flat(o))), inner.norm.register_forward_hook(lambda m, a, o: norms.append(flat(o)))]
        # The positions are given and, for a delta-net layer, the masks too (None, as the whole model gives an unpadded prompt): a cache that holds one delta-net layer only cannot say how long it is.
        past, masks = 0, ({"full_attention": None, "linear_attention": None} if types[k] == "linear_attention" else None)
        with torch.no_grad():
            for c in chunks:
                inner(inputs_embeds=c[None], position_ids=torch.arange(past, past + c.shape[0])[None], attention_mask=masks, cache=cache, use_cache=True)
                past += c.shape[0]
        for h in handles:
            h.remove()
        chunks = outs
        if k == layers - 1:
            reference["final"] = got["final"].contiguous()
            finals = torch.cat(norms[1:])  # the single-token reads' final norms
        del model, inner, layer, mixer, got, cache, handles
        gc.collect()
        seconds.append(round(time.time() - t0, 1))
        print("layer %d (%s) done in %.1f s; experts asked %d; total %.0f s" % (k, types[k], seconds[-1], asked[-1], time.time() - started), flush=True)
    head = get("lm_head.weight").float()
    reference["logits"] = torch.nn.functional.linear(reference["final"], head).contiguous()
    reference["cached_logits"] = torch.nn.functional.linear(finals, head).contiguous()
    cached_gap = float((reference["cached_logits"] - reference["logits"][prefill:]).abs().max())
    save_file(reference, str(out / "reference.safetensors"))
    meta = dict(layers=layers, layer_types=types, ids=ids, prefill=prefill, seconds=seconds, experts_asked=asked, cached_gap=cached_gap, largest_logit=float(reference["logits"].abs().max()),
                transformers=transformers.__version__, torch=torch.__version__, threads=threads, total_seconds=round(time.time() - started, 1))
    if also_whole:
        meta["streamed_against_whole"] = against_whole(ckpt, ids, prefill, text, reference, get, weight_map)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("reference written;", {k: meta[k] for k in ("layers", "cached_gap", "largest_logit", "total_seconds")}, flush=True)


def against_whole(ckpt, ids, prefill, text, reference, get, weight_map):
    """Rehearsal only (a small checkpoint): the whole model in one piece, as `qwen36-real-layers-reference.py` runs it, and the largest gap of every streamed tensor against it."""
    import torch
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    cfg = Qwen3_5MoeTextConfig(**{k: v for k, v in text.items() if k != "model_type"})
    torch.manual_seed(1)
    model = Qwen3_5MoeForCausalLM(cfg).float().eval()
    sd = {("lm_head.weight" if name == "lm_head.weight" else "model." + name[len(P):]): get(name).float() for name in weight_map if name.startswith(P) or name == "lm_head.weight"}
    print("whole model, state dict:", model.load_state_dict(sd, strict=False), flush=True)
    T, hidden = len(ids), text["hidden_size"]
    got, inner = {}, model.model
    handles = []
    for i, layer in enumerate(inner.layers):
        mixer = layer.linear_attn if layer.block_type == "linear_attention" else layer.self_attn
        handles.append(mixer.register_forward_hook(lambda m, a, o, i=i: got.__setitem__("mix.%d" % i, (o[0] if isinstance(o, tuple) else o).detach().reshape(T, -1).clone())))
        handles.append(layer.register_forward_hook(lambda m, a, o, i=i: got.__setitem__("h.%d" % i, (o[0] if isinstance(o, tuple) else o).detach().reshape(T, -1).clone())))

        def routed(m, a, o, i=i):
            got["route.%d" % i], got["route_weight.%d" % i] = o[2].detach().to(torch.int32).clone(), o[1].detach().float().clone()

        handles.append(layer.mlp.gate.register_forward_hook(routed))
    handles.append(inner.norm.register_forward_hook(lambda m, a, o: got.__setitem__("final", o[0].detach().clone())))
    handles.append(inner.embed_tokens.register_forward_hook(lambda m, a, o: got.__setitem__("emb", o[0].detach().clone())))
    tokens = torch.tensor([ids])
    with torch.no_grad():
        got["logits"] = model(input_ids=tokens, use_cache=False).logits[0].float().clone()
        for h in handles:
            h.remove()
        cache = DynamicCache(config=model.config)
        model(input_ids=tokens[:, :prefill], cache=cache, use_cache=True)
        got["cached_logits"] = torch.cat([model(input_ids=tokens[:, t:t + 1], cache=cache, use_cache=True).logits[0].float() for t in range(prefill, T)])
    gaps, routes_same = {}, True
    for key, value in got.items():
        if key.startswith("route.") and not key.startswith("route_weight"):
            routes_same &= bool((value == reference[key]).all())
        else:
            gaps[key] = float((value.float() - reference[key]).abs().max())
    worst = max(gaps.values())
    print("streamed against the whole model: largest gap %.2e over %d tensors; the experts chosen are the same everywhere: %s" % (worst, len(gaps), routes_same), flush=True)
    return dict(largest_gap=worst, tensors=len(gaps), routes_same=routes_same, per_key={k: v for k, v in sorted(gaps.items(), key=lambda kv: -kv[1])[:5]})


if __name__ == "__main__":
    main()
