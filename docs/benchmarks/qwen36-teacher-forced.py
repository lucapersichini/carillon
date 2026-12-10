"""The ring's own answers given to transformers' own code, token by token (teacher forcing): at every position of what the ring wrote, which token the ORIGINAL model would have chosen, and how likely it finds
the one the ring chose. Made for the four thinking answers of PERF-362 that end in a loop (roadmap R7): if the original model chooses the ring's token at every position, it would write the same loop greedily from the
same prompt, so the loop is the model's and not the ring's.

The model is built as in `qwen36-streamed-reference.py` (PERF-360): one layer at a time from transformers' own classes (`Qwen3_5MoeForCausalLM` with ONE layer of the real type, float32, the real weights of that layer
read from the checkpoint's shards), run on the float32 output of the layer before, from the real embedding rows to the real output head; every sequence goes through a layer before the next layer is built.
Each sequence is the prompt followed by the tokens the ring wrote (all but the last, which no position after it needs); the logits of position p are compared with the ring's token at p + 1.

Written to OUT_DIR/teacher.json, per sequence and per written token (arrays in the order written): `top` the reference's most likely token, `lp_top` its log-probability, `lp_ours` the log-probability of the
ring's token, `rank` how many tokens the reference finds more likely than the ring's (0 when they agree), `top5` and `lp_top5`; and a summary per sequence (positions, agreements, positions where the ring's token
has a reference probability under 1 percent, agreement in bands of 2,048 written tokens). What the result means is decided in docs/benchmarks/qwen36-coding/README.md, written before the first run.

Usage: python -I qwen36-teacher-forced.py CHECKPOINT_DIR SEQUENCES_JSON OUT_DIR [--threads N] [--chunk 256] [--also-whole]
  SEQUENCES_JSON  {"schema": "qwen36-teacher-sequences-v1", "sequences": [{"name": ..., "prompt": [ids], "written": [ids]}, ...]}
  --also-whole    rehearsal only (a small checkpoint): the whole model in one piece too, and the largest gap of the log-probabilities and whether the top tokens are the same
Needs torch (CPU), transformers with `qwen3_5_moe`, safetensors; written for torch 2.15.0 and transformers 5.24.1 (those of PERF-360).
"""
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

P = "model.language_model."
TINY_VOCAB = 16  # the per-layer model's own embedding and head are never used
SCHEMA = "qwen36-teacher-sequences-v1"
BAND = 2048


def read_sequences(path, vocab):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA or not isinstance(data.get("sequences"), list) or not 1 <= len(data["sequences"]) <= 8:
        raise SystemExit("not a sequences file of 1 to 8 sequences")
    names = set()
    for s in data["sequences"]:
        if not isinstance(s.get("name"), str) or s["name"] in names or not s.get("prompt") or not s.get("written") or len(s["prompt"]) + len(s["written"]) > 20000:
            raise SystemExit("a sequence without a name, prompt or written tokens, a name twice, or longer than 20,000 tokens")
        if not all(type(t) is int and 0 <= t < vocab for t in s["prompt"] + s["written"]):
            raise SystemExit("a token id outside the checkpoint's vocabulary in " + s["name"])
        names.add(s["name"])
    return data["sequences"]


def main():
    args = sys.argv[1:]
    threads, chunk, also_whole = os.cpu_count() or 4, 256, False
    for flag in ("--threads", "--chunk"):
        if flag in args:
            at = args.index(flag)
            value = int(args[at + 1])
            del args[at:at + 2]
            if flag == "--threads":
                threads = value
            else:
                chunk = value
    if "--also-whole" in args:
        args.remove("--also-whole")
        also_whole = True
    if len(args) != 3:
        raise SystemExit(__doc__)
    ckpt, seq_path, out = Path(args[0]), Path(args[1]), Path(args[2])
    out.mkdir(parents=True, exist_ok=True)
    for var, value in dict(HF_HOME=out / ".hf", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false").items():
        os.environ[var] = str(value)
    import torch
    import transformers
    from safetensors import safe_open
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    torch.set_num_threads(threads)
    config = json.loads((ckpt / "config.json").read_text())
    text = dict(config["text_config"])
    types, layers, hidden = list(text["layer_types"]), int(text["num_hidden_layers"]), int(text["hidden_size"])
    assert len(types) == layers, (len(types), layers)
    sequences = read_sequences(seq_path, int(text["vocab_size"]))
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
        return (o[0] if isinstance(o, tuple) else o).detach().reshape(-1, hidden).clone()

    started = time.time()
    ids = [s["prompt"] + s["written"][:-1] for s in sequences]
    xs = [get_rows(P + "embed_tokens.weight", seq) for seq in ids]
    finals = [None] * len(sequences)
    seconds = []
    for k in range(layers):
        t0 = time.time()
        model = one_layer_model(k)
        inner, layer = model.model, model.model.layers[0]
        for i, x in enumerate(xs):
            got = {}
            handles = [layer.register_forward_hook(lambda m, a, o: got.__setitem__("h", flat(o))),
                       inner.norm.register_forward_hook(lambda m, a, o: got.__setitem__("final", flat(o)))]
            with torch.no_grad():
                inner(inputs_embeds=x[None], use_cache=False)
            for h in handles:
                h.remove()
            xs[i] = got["h"]
            if k == layers - 1:
                finals[i] = got["final"]
        del model, inner, layer
        gc.collect()
        seconds.append(round(time.time() - t0, 1))
        print("layer %d (%s) done in %.1f s; total %.0f s" % (k, types[k], seconds[-1], time.time() - started), flush=True)
    head = get("lm_head.weight").float()
    results = []
    for s, final in zip(sequences, finals):
        results.append(compare(torch, s, final[len(s["prompt"]) - 1:], head, chunk))
        print("%s: %s" % (s["name"], json.dumps(results[-1]["summary"])), flush=True)
    meta = dict(schema="qwen36-teacher-v1", layers=layers, layer_types=types, seconds=seconds, threads=threads, chunk=chunk, transformers=transformers.__version__, torch=torch.__version__,
                total_seconds=round(time.time() - started, 1), sequences=results)
    if also_whole:
        meta["streamed_against_whole"] = against_whole(torch, text, sequences, results, get, weight_map, Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM)
    (out / "teacher.json").write_text(json.dumps(meta))
    print("written", out / "teacher.json", "in %.0f s" % meta["total_seconds"], flush=True)


def compare(torch, s, final, head, chunk):
    """`final[j]` is the final norm's output at the position before the ring's j-th written token: the reference's choice there against the ring's."""
    ours_all = torch.tensor(s["written"])
    top, lp_top, lp_ours, rank, top5, lp_top5 = [], [], [], [], [], []
    with torch.no_grad():
        for a in range(0, len(s["written"]), chunk):
            logits = torch.nn.functional.linear(final[a:a + chunk], head)
            lp = torch.log_softmax(logits, dim=-1)
            ours = ours_all[a:a + chunk]
            mine = lp.gather(1, ours[:, None])[:, 0]
            best = lp.topk(5, dim=-1)
            top += best.indices[:, 0].tolist()
            lp_top += best.values[:, 0].tolist()
            lp_ours += mine.tolist()
            rank += (lp > mine[:, None]).sum(dim=1).tolist()
            top5 += best.indices.tolist()
            lp_top5 += [[round(v, 5) for v in row] for row in best.values.tolist()]
    n = len(top)
    agree = [rank[j] == 0 for j in range(n)]
    unlikely = [j for j in range(n) if lp_ours[j] < math.log(0.01)]
    bands = []
    for a in range(0, n, BAND):
        part = agree[a:a + BAND]
        bands.append(dict(written_from=a, positions=len(part), agree=sum(part)))
    summary = dict(positions=n, agree=sum(agree), disagree=n - sum(agree), unlikely_under_1_percent=len(unlikely), first_disagreement=next((j for j in range(n) if not agree[j]), None),
                   last_disagreement=next((j for j in reversed(range(n)) if not agree[j]), None), bands=bands)
    return dict(name=s["name"], prompt_tokens=len(s["prompt"]), written=s["written"], summary=summary, top=top, lp_top=[round(v, 5) for v in lp_top], lp_ours=[round(v, 5) for v in lp_ours], rank=rank,
                top5=top5, lp_top5=lp_top5)


def against_whole(torch, text, sequences, results, get, weight_map, Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM):
    """Rehearsal only (a small checkpoint): the whole model in one piece, the log-probabilities of the ring's tokens and the top tokens against the streamed ones."""
    cfg = Qwen3_5MoeTextConfig(**{k: v for k, v in text.items() if k != "model_type"})
    torch.manual_seed(1)
    model = Qwen3_5MoeForCausalLM(cfg).float().eval()
    sd = {("lm_head.weight" if name == "lm_head.weight" else "model." + name[len(P):]): get(name).float() for name in weight_map if name.startswith(P) or name == "lm_head.weight"}
    print("whole model, state dict:", model.load_state_dict(sd, strict=False), flush=True)
    worst, differ, positions = 0.0, 0, 0
    for s, r in zip(sequences, results):
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([s["prompt"] + s["written"][:-1]]), use_cache=False).logits[0, len(s["prompt"]) - 1:].float()
        lp = torch.log_softmax(logits, dim=-1)
        mine = lp.gather(1, torch.tensor(s["written"])[:, None])[:, 0]
        worst = max(worst, float((mine - torch.tensor(r["lp_ours"])).abs().max()))
        differ += sum(a != b for a, b in zip(lp.argmax(dim=-1).tolist(), r["top"]))
        positions += len(r["top"])
    print("streamed against the whole model: largest gap of a log-probability %.2e; top tokens different at %d of %d positions" % (worst, differ, positions), flush=True)
    return dict(largest_lp_gap=worst, top_different=differ, positions=positions)


if __name__ == "__main__":
    main()
