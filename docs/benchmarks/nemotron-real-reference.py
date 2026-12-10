"""The float32 reference of the model's OWN code on the REAL Nemotron-H checkpoint (or the tiny one), streamed layer by layer, and the token lists of the quality texts: what `mesh-model`'s `nemotron-check` example compares the Rust model with.

The real checkpoint is 63 GB of BF16: it is never held whole. For every block of the pattern this script builds the real `NemotronHBlock` (the model's own class, on the `meta` device, so nothing is initialised), assigns that block's tensors read from the safetensors shards as float32, runs the block on the
stream of the first CHECK_TOKENS tokens and drops it. It writes in OUT_DIR:
  reference.safetensors  `ids` (I32), `emb`, `h.N` (the stream after block N), `final` (after the final norm), `logits` (all positions), `route.N` (the experts MoE layer N chose at each position)
  texts.safetensors      `text.K` (I32): the first TEXT_TOKENS tokens of text K of the corpus, by the checkpoint's own tokenizer (the quality texts of `nemotron-check`)
  meta.json              versions, sizes, seconds a phase
The arithmetic is float32 on the BF16 weights' values (the same numbers the Rust model reads), as `nemotron-tiny-reference.py` does for the tiny model: the Rust model must agree up to float32 summation order.

Usage: python -I nemotron-real-reference.py MODEL_DIR OUT_DIR [--corpus FILE] [--check-tokens 32] [--texts 2] [--text-tokens 256] [--ids-file FILE] [--char-tokenizer]
  MODEL_DIR holds config.json, configuration_nemotron_h.py, modeling_nemotron_h.py, the safetensors shards and the tokenizer files; needs torch (CPU), transformers 4.55.4, safetensors, einops, and `census.py` of
  cloud-pilot/full_checkpoint (CENSUS_DIR, default: next to this repository's checkout) for the CPU compatibility patches of the model's remote code.
  --ids-file FILE   a safetensors file whose `ids` are the check tokens (the tiny model's committed reference); --char-tokenizer: the character tokenizer of the tiny model instead of the checkpoint's own.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--corpus", default=str(REPO / "cloud-pilot/full_checkpoint/census-corpus.txt"))
    ap.add_argument("--check-tokens", type=int, default=32)
    ap.add_argument("--texts", type=int, default=2)
    ap.add_argument("--text-tokens", type=int, default=256)
    ap.add_argument("--ids-file")
    ap.add_argument("--char-tokenizer", action="store_true")
    args = ap.parse_args()
    model_dir, out = Path(args.model_dir).resolve(), Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for var, value in dict(HF_HOME=out / ".hf", HF_MODULES_CACHE=out / ".hf-modules", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false").items():
        os.environ[var] = str(value)
    sys.path.insert(0, os.environ.get("CENSUS_DIR") or str(REPO / "cloud-pilot/full_checkpoint"))
    import census
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    started, seconds = time.time(), {}
    census.cpu_compat(torch)
    import transformers
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    # "eager" is the model class whose attention is right for the real widths (32 heads of 128 against a hidden size of 2688: the "sdpa" subclass views the output as `hidden_size` wide and fails); both are causal softmax attention
    cfg._attn_implementation = "eager"
    block_class = get_class_from_dynamic_module("modeling_nemotron_h.NemotronHBlock", str(model_dir), local_files_only=True)
    norm_class = get_class_from_dynamic_module("modeling_nemotron_h.NemotronHRMSNorm", str(model_dir), local_files_only=True)

    # the tensors: name -> shard
    shards = sorted(model_dir.glob("*.safetensors"))
    where = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt") as f:
            for name in f.keys():
                where[name] = shard
    handles = {}

    def tensor(name):
        shard = where[name]
        if shard not in handles:
            handles[shard] = safe_open(str(shard), framework="pt")
        return handles[shard].get_tensor(name)

    # ---- the tokens
    if args.ids_file:
        ids = load_file(args.ids_file)["ids"].to(torch.long)
    else:
        tokenizer = None
        if args.char_tokenizer:
            chars = [chr(c) for c in range(32, 127)] + ["\n"]
            vocab = {c: 3 + i for i, c in enumerate(chars)}
            encode = lambda text: [vocab.get(c, 0) for c in text]
        else:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            encode = lambda text: tokenizer(text).input_ids
        corpus = Path(args.corpus).read_text(encoding="utf-8", errors="replace")
        # K texts: consecutive windows of the corpus, each long enough for TEXT_TOKENS tokens
        window = max(2000, len(corpus) // max(args.texts, 1))
        texts = []
        for k in range(args.texts):
            ids_k = encode(corpus[k * window:(k + 1) * window])[: args.text_tokens]
            texts.append(torch.tensor(ids_k, dtype=torch.int32))
        save_file({"text.%d" % k: t.contiguous() for k, t in enumerate(texts)}, str(out / "texts.safetensors"))
        ids = texts[0][: args.check_tokens].to(torch.long)
    T, H = int(ids.shape[0]), cfg.hidden_size
    seconds["tokens"] = time.time() - started

    # ---- the stream, block by block, float32
    t0 = time.time()
    captured, routes = {}, {}
    embed = tensor("backbone.embeddings.weight")
    h = embed[ids].float()[None]
    captured["emb"] = h[0].clone()
    position = torch.arange(T)
    with torch.no_grad():
        for i in range(cfg.num_hidden_layers):
            with torch.device("meta"):
                block = block_class(cfg, layer_idx=i)
            prefix = "backbone.layers.%d." % i
            state = {n[len(prefix):]: tensor(n).float() for n in where if n.startswith(prefix)}
            block.load_state_dict(state, assign=True, strict=True)
            block.eval()
            if block.block_type == "moe":
                block.mixer.gate.register_forward_hook(lambda m, a, o, i=i: routes.__setitem__("route.%d" % i, o[0].detach().to(torch.int32).clone()))
            h = block(h, cache_params=None, cache_position=position, attention_mask=None)
            captured["h.%d" % i] = h[0].clone()
            del block, state
            if i % 8 == 7:
                print("block %d done, %.0f s" % (i + 1, time.time() - t0), flush=True)
        norm = norm_class(H, eps=cfg.layer_norm_epsilon)
        norm.weight.data = tensor("backbone.norm_f.weight").float()
        final = norm(h)
        captured["final"] = final[0].clone()
        logits = final[0] @ tensor("lm_head.weight").float().T
    seconds["stream"] = time.time() - t0
    ref = {"ids": ids.to(torch.int32), "logits": logits.contiguous()}
    ref.update({k: v.float().contiguous() for k, v in captured.items()})
    ref.update({k: v.contiguous() for k, v in routes.items()})
    save_file(ref, str(out / "reference.safetensors"))
    meta = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "layers": cfg.num_hidden_layers,
        "check_tokens": T,
        "seconds": seconds,
        "model_dir_files": len(shards),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("wrote", sorted(p.name for p in out.iterdir() if not p.name.startswith(".")), meta)


if __name__ == "__main__":
    main()
