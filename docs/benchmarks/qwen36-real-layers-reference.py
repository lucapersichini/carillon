"""Two layers of the REAL Qwen3.6-35B-A3B weights against transformers' own code (roadmap R6, ADR 0103 step 5): what `crates/mesh-model/tests/qwen36_real_layers.rs` is checked against.

Layer 0 (gated delta-net) and layer 3 (full attention) of the pinned checkpoint (or the real layers named by `--layers`, in the order given) become layers 0, 1, ... of a folder (`layer_types` = the real types of those layers; the real sizes, 256 experts, the real router). Nothing but byte ranges of the
checkpoint is read (HTTP `Range`; the repository is public and nothing is sent but the range): the weight index (98 KB), the headers of the shards that hold the tensors, every tensor of the two layers except the experts
(137 MB), 16 prompt tokens' embedding rows and a reduced vocabulary of 4,096 rows of the embedding and of the output head (the prompt's tokens first, then real ids 0, 1, 2 ... ; one contiguous read each), and **the
experts the prompt is routed to**, found by running the reference: a pass of the reference runs on what is fetched, the experts of the first layer that asked for one not fetched are fetched, and the pass runs again until
nothing more is asked (the whole read and the cached read, the first PREFILL tokens at once and then one at a time). An expert never asked for is zero in the folder, which cannot matter: no position is routed to it.

Every network read is logged (`net.jsonl`) and refused beyond `--cap-bytes` (default 2,000,000,000); what was read is cached under `parts/`, so a rerun reads nothing.

Written to OUT_DIR/folder (never into the repository: about 3.4 GB, mostly zeros):
  config.json, model.safetensors   the real layout and numbers of the two layers; BF16 as published (the published `A_log` and `dt_bias` are BF16, not F32 as the tiny model assumed)
  reference.safetensors            `ids` (the prompt in the reduced vocabulary), `real_ids`, `prefill`, `emb`, `mix.N`, `h.N`, `final`, `logits`, `route.N`, `route_weight.N`, `cached_logits`

The reference is the multimodal class of transformers loading the folder (checked: no unexpected or mismatched key, nothing missing but the vision tower, the same logits), in float32 on the numbers the files hold.

Usage: python -I qwen36-real-layers-reference.py OUT_DIR TOKENIZER_JSON CONFIG_JSON [--cap-bytes N] [--layers 0,3] [--workers 8]
  --layers      the real layers to check, a few at a time (each is held in float32 by the reference: about 3.2 GB a layer); default 0,3, the first run of 2026-12-06
  OUT_DIR       an empty folder with room for 4 GB
  TOKENIZER_JSON, CONFIG_JSON   `tokenizer.json` and `config.json` of the pinned revision (small files, read from the model page beforehand)
Needs torch (CPU), transformers with `qwen3_5_moe`, tokenizers, safetensors; run on 2026-12-06 with torch 2.15.0 and transformers 5.24.1.
"""
import gc
import hashlib
import json
import os
import struct
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "Qwen/Qwen3.6-35B-A3B"
REV = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
BASE = "https://huggingface.co/%s/resolve/%s/" % (REPO, REV)
UA = "mesh-moe-layer-check/1.0"
P = "model.language_model."
LAYERS = (0, 3)  # real layers (`--layers`); layers 0, 1, ... of the folder
TEXT = "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n"
T = 16  # prompt tokens
PREFILL = 12  # of them read at once, the rest one at a time
V = 4096  # the folder's vocabulary
ROW = 2048 * 2
EXPERT = {"gate_up_proj": 1024 * 2048 * 2, "down_proj": 2048 * 512 * 2}  # bytes of one expert's slice
SHAPE = {"gate_up_proj": (256, 1024, 2048), "down_proj": (256, 2048, 512)}
VISION = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, in_channels=3, patch_size=16, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=2048, num_position_embeddings=16)

OUT = None
CAP = 2_000_000_000
WORKERS = 8  # reads at once (the cap is still checked before and after every read)
LOCK = threading.Lock()


# ---- network: byte ranges only, logged, capped, cached -------------------------------------------------------------------------------------------------------------------------------------------------------

def used():
    log = OUT / "net.jsonl"
    return sum(json.loads(line)["bytes"] for line in log.read_text().splitlines() if line.strip()) if log.exists() else 0


def http(name, start=None, end=None):
    want = None if start is None else end - start + 1
    if want is not None and used() + want > CAP:
        raise SystemExit("STOP: %d bytes already read, this read of %d would pass the cap %d" % (used(), want, CAP))
    headers = {"User-Agent": UA}
    if start is not None:
        headers["Range"] = "bytes=%d-%d" % (start, end)
    last = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + name, headers=headers), timeout=120) as r:
                data, status = r.read(), r.status
            if start is not None and status != 206:
                raise RuntimeError("range read answered %d" % status)
            if want is not None and len(data) != want:
                raise RuntimeError("got %d bytes, wanted %d" % (len(data), want))
            with LOCK:
                if used() + len(data) > CAP:
                    raise SystemExit("STOP: over the cap")
                with open(OUT / "net.jsonl", "a") as log:
                    log.write(json.dumps({"file": name, "start": start, "bytes": len(data), "t": round(time.time())}) + "\n")
            return data
        except SystemExit:
            raise
        except Exception as e:  # noqa
            last = e
            time.sleep(2 * (attempt + 1))
    raise SystemExit("network read failed: %s %s %r" % (name, headers.get("Range"), last))


def part(shard, start, length):
    cache = OUT / "parts"
    cache.mkdir(exist_ok=True)
    key = cache / hashlib.sha1(("%s %d %d" % (shard, start, length)).encode()).hexdigest()
    if key.exists() and key.stat().st_size == length:
        return key.read_bytes()
    data = http(shard, start, start + length - 1)
    key.write_bytes(data)
    return data


def index():
    path = OUT / "index.json"
    if not path.exists():
        path.write_bytes(http("model.safetensors.index.json"))
    return json.loads(path.read_text())


def header(shard):
    path = OUT / "headers" / (shard + ".json")
    if path.exists():
        return json.loads(path.read_text())
    n = struct.unpack("<Q", part(shard, 0, 8))[0]
    h = json.loads(part(shard, 8, n))
    h["__data_start__"] = 8 + n
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(h))
    return h


def locate(name):
    """(shard, dtype, shape, absolute start of the tensor's bytes, byte length)"""
    shard = index()["weight_map"][name]
    h = header(shard)
    t = h[name]
    return shard, t["dtype"], t["shape"], h["__data_start__"] + t["data_offsets"][0], t["data_offsets"][1] - t["data_offsets"][0]


def tensor_part(name, rel_start, length):
    shard, _, _, start, total = locate(name)
    assert rel_start + length <= total, (name, rel_start, length, total)
    return part(shard, start + rel_start, length)


# ---- the prompt, the reduced vocabulary, the tensors that are not experts ------------------------------------------------------------------------------------------------------------------------------------

def fetch_plain(tokenizer_json):
    from tokenizers import Tokenizer
    wm = index()["weight_map"]
    ids = Tokenizer.from_file(str(tokenizer_json)).encode(TEXT).ids[:T]
    assert len(ids) == T, len(ids)
    unique = list(dict.fromkeys(ids))
    block, i = [], 0
    while len(unique) + len(block) < V:
        if i not in unique:
            block.append(i)
        i += 1
    real_of = unique + block  # folder id -> real id; the block is the real ids 0 .. i-1 (the prompt's own skipped)
    new_of = {r: n for n, r in enumerate(real_of)}
    (OUT / "prompt.json").write_text(json.dumps({"text": TEXT, "real_ids": ids, "ids": [new_of[r] for r in ids], "real_of": real_of, "block_end": i}))
    for name in (P + "embed_tokens.weight", "lm_head.weight"):
        for r in unique:
            tensor_part(name, r * ROW, ROW)
        tensor_part(name, 0, i * ROW)
    for k in [P + "norm.weight"] + [k for L in LAYERS for k in sorted(wm) if k.startswith(P + "layers.%d." % L) and ".mlp.experts." not in k]:
        tensor_part(k, 0, locate(k)[4])
    print("prompt tokens", ids, "; plain tensors, rows and headers read; network bytes so far", used(), flush=True)


# ---- the reference run on the real numbers -------------------------------------------------------------------------------------------------------------------------------------------------------------------

def run_reference(config_json):
    for var, value in dict(HF_HOME=OUT / ".hf", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false").items():
        os.environ[var] = str(value)
    import torch
    import transformers
    from safetensors.torch import save_file
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeForConditionalGeneration

    torch.set_num_threads(4)
    folder = OUT / "folder"
    folder.mkdir(exist_ok=True)
    real_config = json.loads(Path(config_json).read_text())
    prompt = json.loads((OUT / "prompt.json").read_text())
    ids_, real_of = prompt["ids"], prompt["real_of"]
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}

    def fkey(real):  # real layer LAYERS[n] is layer n of the folder
        for n, real_layer in enumerate(LAYERS):
            if real.startswith(P + "layers.%d." % real_layer):
                return real.replace(P + "layers.%d." % real_layer, P + "layers.%d." % n, 1)
        return real

    def mkey(folder_key):  # the key inside the text-only model of the reference
        return folder_key if folder_key.startswith("lm_head.") else "model." + folder_key[len(P):]

    def as_tensor(data, dt, shape):
        return torch.frombuffer(bytearray(data), dtype=dtypes[dt]).reshape(shape)

    wm = index()["weight_map"]
    plain = {}  # folder key -> (dtype, shape, raw bytes)
    for k in [P + "norm.weight"] + [k for L in LAYERS for k in sorted(wm) if k.startswith(P + "layers.%d." % L) and ".mlp.experts." not in k]:
        _, dt, shape, _, n = locate(k)
        plain[fkey(k)] = (dt, shape, tensor_part(k, 0, n))
    own = set(prompt["real_ids"])
    for name in (P + "embed_tokens.weight", "lm_head.weight"):
        block = tensor_part(name, 0, prompt["block_end"] * ROW)
        rows = b"".join(tensor_part(name, r * ROW, ROW) if r in own else block[r * ROW:(r + 1) * ROW] for r in real_of)
        plain[name] = (locate(name)[1], [V, 2048], rows)

    text = dict(real_config["text_config"])
    text.update(num_hidden_layers=len(LAYERS), layer_types=[text["layer_types"][real_layer] for real_layer in LAYERS], vocab_size=V)
    cfg = Qwen3_5MoeTextConfig(**{k: v for k, v in text.items() if k != "model_type"})
    torch.manual_seed(1)
    model = Qwen3_5MoeForCausalLM(cfg).float().eval()
    sd = {mkey(k): as_tensor(d, dt, shape).float() for k, (dt, shape, d) in plain.items()}
    layers = range(len(LAYERS))
    fetched = {(i, w): {} for i in layers for w in EXPERT}  # (folder layer, tensor) -> {expert: bytes}
    for i in layers:
        for w in EXPERT:
            sd["model.layers.%d.mlp.experts.%s" % (i, w)] = torch.zeros(SHAPE[w])
    print("state dict loaded strictly:", model.load_state_dict(sd, strict=True), flush=True)
    del sd
    gc.collect()
    params = dict(model.named_parameters())

    def fetch_experts(layer, experts):
        for w, per in EXPERT.items():
            name = P + "layers.%d.mlp.experts.%s" % (LAYERS[layer], w)
            runs = []
            for e in sorted(set(experts) - set(fetched[(layer, w)])):
                if runs and runs[-1][1] == e:
                    runs[-1][1] = e + 1
                else:
                    runs.append([e, e + 1])
            with ThreadPoolExecutor(WORKERS) as pool:  # a read of one expert takes about 3 s of which little is transfer: several at once
                reads = list(pool.map(lambda run: tensor_part(name, run[0] * per, (run[1] - run[0]) * per), runs))
            for (a, b), data in zip(runs, reads):
                params["model.layers.%d.mlp.experts.%s" % (layer, w)].data[a:b] = as_tensor(data, "BF16", (b - a,) + SHAPE[w][1:]).float()
                for e in range(a, b):
                    fetched[(layer, w)][e] = data[(e - a) * per:(e - a + 1) * per]

    def one_pass():
        captured, inner = {}, model.model
        handles = [inner.embed_tokens.register_forward_hook(lambda m, a, o: captured.__setitem__("emb", o[0].detach().clone()))]
        for i, layer in enumerate(inner.layers):
            mixer = layer.linear_attn if layer.block_type == "linear_attention" else layer.self_attn
            handles.append(mixer.register_forward_hook(lambda m, a, o, i=i: captured.__setitem__("mix.%d" % i, (o[0] if isinstance(o, tuple) else o).detach().reshape(T, -1).clone())))
            handles.append(layer.register_forward_hook(lambda m, a, o, i=i: captured.__setitem__("h.%d" % i, (o[0] if isinstance(o, tuple) else o).detach().reshape(T, -1).clone())))

            def routes(m, a, o, i=i):
                captured["route.%d" % i] = o[2].detach().to(torch.int32).clone()
                captured["route_weight.%d" % i] = o[1].detach().float().clone()

            handles.append(layer.mlp.gate.register_forward_hook(routes))
        handles.append(inner.norm.register_forward_hook(lambda m, a, o: captured.__setitem__("final", o[0].detach().clone())))
        ids = torch.tensor([ids_])
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False).logits[0].float().clone()
            for h in handles:
                h.remove()
            seen = {i: set() for i in layers}
            hs = [layer.mlp.gate.register_forward_hook(lambda m, a, o, i=i: seen[i].update(o[2].reshape(-1).tolist())) for i, layer in enumerate(inner.layers)]
            cache = DynamicCache(config=model.config)
            model(input_ids=ids[:, :PREFILL], cache=cache, use_cache=True)
            cached = torch.cat([model(input_ids=ids[:, t:t + 1], cache=cache, use_cache=True).logits[0].float() for t in range(PREFILL, T)])
            for h in hs:
                h.remove()
        asked = [set(captured["route.%d" % i].reshape(-1).tolist()) | seen[i] for i in layers]
        return captured, logits, cached, asked

    t0, n = time.time(), 0
    while True:
        n += 1
        captured, logits, cached, asked = one_pass()
        missing = [sorted(asked[i] - set(fetched[(i, "gate_up_proj")])) for i in layers]
        print("pass %d (%.0f s): experts asked %s, still to fetch %s, network bytes %d" % (n, time.time() - t0, [len(a) for a in asked], [len(m) for m in missing], used()), flush=True)
        first = next((i for i in layers if missing[i]), None)
        if first is None:
            break
        fetch_experts(first, missing[first])
    cached_gap = float((cached - logits[PREFILL:]).abs().max())
    print("experts asked per layer", [len(a) for a in asked], "of 256; cached against whole read: largest logit gap %.1e; largest logit %.2f" % (cached_gap, float(logits.abs().max())))

    reference = {"ids": torch.tensor(ids_, dtype=torch.int32), "real_ids": torch.tensor(prompt["real_ids"], dtype=torch.int32), "prefill": torch.tensor([PREFILL], dtype=torch.int32), "logits": logits, "cached_logits": cached}
    reference.update({k: v.contiguous() if v.dtype == torch.int32 else v.float().contiguous() for k, v in captured.items()})
    save_file(reference, str(folder / "reference.safetensors"))

    config = dict(architectures=["Qwen3_5MoeForConditionalGeneration"], model_type="qwen3_5_moe", tie_word_embeddings=False, image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123,
                  text_config=text, vision_config=VISION)
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    items = [(k, dt, list(shape), len(d), lambda d=d: [d]) for k, (dt, shape, d) in plain.items()]
    zero = {w: bytes(per) for w, per in EXPERT.items()}
    for i in layers:
        for w, per in EXPERT.items():
            items.append((P + "layers.%d.mlp.experts.%s" % (i, w), "BF16", list(SHAPE[w]), 256 * per, lambda i=i, w=w: (fetched[(i, w)].get(e, zero[w]) for e in range(256))))
    items.sort(key=lambda it: it[0])
    head, off = {}, 0
    for k, dt, shape, nbytes, _ in items:
        head[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    head["__metadata__"] = {"format": "pt"}
    hb = json.dumps(head, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(folder / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, _, _, _, chunks in items:
            for c in chunks():
                f.write(c)
    print("folder written:", {p.name: p.stat().st_size for p in folder.iterdir()})
    (OUT / "summary.json").write_text(json.dumps({"experts_asked": [len(a) for a in asked], "network_bytes": used(), "cached_gap": cached_gap, "transformers": transformers.__version__, "torch": torch.__version__}))

    # the check the tiny model had: the reference's own multimodal class reads the folder with no unexpected or mismatched key and gives the same logits
    del model, params, captured
    gc.collect()
    loaded, info = Qwen3_5MoeForConditionalGeneration.from_pretrained(str(folder), output_loading_info=True, dtype=torch.float32)
    missing_keys = [k for k in info["missing_keys"] if not k.startswith("model.visual.")]
    with torch.no_grad():
        reread = loaded.eval()(input_ids=torch.tensor([ids_]), use_cache=False).logits[0].float()
    print("read back: missing (not the vision tower) %s, unexpected %s, mismatched %s; logits gap %.1e" % (missing_keys[:5], list(info["unexpected_keys"])[:5], list(info["mismatched_keys"])[:5], float((reread - logits).abs().max())))
    print("network bytes in all", used())


def main():
    global OUT, CAP, LAYERS, WORKERS
    args = sys.argv[1:]
    if "--layers" in args:
        at = args.index("--layers")
        LAYERS = tuple(int(x) for x in args[at + 1].split(","))
        assert len(set(LAYERS)) == len(LAYERS) and all(0 <= x < 40 for x in LAYERS), LAYERS
        del args[at:at + 2]
    if "--workers" in args:
        at = args.index("--workers")
        WORKERS = int(args[at + 1])
        del args[at:at + 2]
    if "--cap-bytes" in args:
        at = args.index("--cap-bytes")
        CAP = int(args[at + 1])
        del args[at:at + 2]
    if len(args) != 3:
        raise SystemExit(__doc__)
    OUT = Path(args[0]).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    fetch_plain(args[1])
    run_reference(args[2])


if __name__ == "__main__":
    main()
