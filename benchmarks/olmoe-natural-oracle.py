"""Development-only first-layer OLMoE text/attention/sparse oracle, no generation."""
import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import time
from olmoe_range_common import MODEL, REVISION, SHARD, PREFIX, digest, fetch_artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse", type=Path, required=True,
                        help="verified sparse oracle directory; cached experts/router only")
    parser.add_argument("--tokenizers-path", type=Path,
                        help="optional isolated development package directory")
    args = parser.parse_args()
    if args.tokenizers_path:
        sys.path.insert(0, str(args.tokenizers_path.resolve()))
    import torch
    import torch.nn.functional as F
    import tokenizers
    if tokenizers.__version__ != "0.22.1":
        raise ValueError("requires tokenizers==0.22.1")
    torch.set_num_threads(1)
    started = time.perf_counter()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    old = json.loads((args.reuse / "oracle.json").read_text())
    if old["model"] != MODEL or old["revision"] != REVISION:
        raise ValueError("cached model/revision mismatch")
    records = []

    def fetch(*a, **kw):
        return fetch_artifact(out, records, *a, **kw)

    config = json.loads(fetch("config.json", "config.json"))
    expected = dict(model_type="olmoe", hidden_act="silu", attention_dropout=0.0,
                    hidden_size=2048, num_attention_heads=16, num_key_value_heads=16,
                    rope_theta=10000.0, max_position_embeddings=4096, attention_bias=False,
                    clip_qkv=None, rope_scaling=None, norm_topk_prob=False,
                    intermediate_size=1024, num_experts=64, num_experts_per_tok=8)
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("unsupported checkpoint configuration")
    if config.get("rms_norm_eps", 1e-5) != 1e-5:
        raise ValueError("unsupported normalization epsilon")
    card = fetch("README.md", "README.md").decode()
    if "license: apache-2.0" not in card.split("---", 2)[1]:
        raise ValueError("unexpected model license")
    index = json.loads(fetch("model.safetensors.index.json", "index.json"))["weight_map"]
    header_size = struct.unpack("<Q", fetch(SHARD, "prefix.bin", 0, 8))[0]
    if not 2 <= header_size <= 1024 * 1024:
        raise ValueError("header limit")
    header = json.loads(fetch(SHARD, "header.json", 8, header_size))

    def raw(name, shape, stem, row=None):
        info = header[name]
        start, end = info["data_offsets"]
        if (index[name] != SHARD or info["dtype"] != "BF16" or info["shape"] != shape
                or end-start != math.prod(shape)*2):
            raise ValueError("unexpected source tensor layout")
        if row is not None:
            if not 0 <= row < shape[0]:
                raise ValueError("invalid embedding row")
            start += row * shape[1]*2
            end = start + shape[1]*2
        return fetch(SHARD, stem+".bin", 8+header_size+start, end-start)

    def bundle(stem, names, shapes, parts):
        views, offset = {}, 0
        for name, shape, part in zip(names, shapes, parts):
            views[name] = dict(dtype="BF16", shape=shape, data_offsets=[offset, offset+len(part)])
            offset += len(part)
        views["__metadata__"] = dict(source=MODEL, revision=REVISION, scope=stem)
        encoded = json.dumps(views, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        data = struct.pack("<Q", len(encoded)) + encoded + b"".join(parts)
        filename = stem+".safetensors"
        (out / filename).write_bytes(data)
        desc = dict(file=filename, sha256=digest(data), bytes=len(data), names=names)
        weights = [torch.frombuffer(bytearray(p), dtype=torch.bfloat16).reshape(s).float()
                   for p, s in zip(parts, shapes)]
        return desc, weights

    def extract(stem, names, shapes):
        return bundle(stem, names, shapes,
                      [raw(n, s, f"{stem}-{i}") for i, (n, s) in enumerate(zip(names, shapes))])

    def reuse(desc, filename):
        if desc["file"] != filename:
            raise ValueError("noncanonical cached filename")
        source = args.reuse / filename
        if source.stat().st_size > 32*1024*1024:
            raise ValueError("cache source limit")
        data = source.read_bytes()
        if len(data) != desc["bytes"] or digest(data) != desc["sha256"]:
            raise ValueError("cache integrity mismatch")
        shutil.copyfile(source, out / filename)
        size = struct.unpack("<Q", data[:8])[0]
        views = json.loads(data[8:8+size])
        weights = []
        for name in desc["names"]:
            v = views[name]
            a, b = v["data_offsets"]
            if v["dtype"] != "BF16":
                raise ValueError("unexpected cached precision")
            weights.append(torch.frombuffer(bytearray(data[8+size+a:8+size+b]),
                                             dtype=torch.bfloat16).reshape(v["shape"]).float())
        return desc, weights

    fetch("tokenizer.json", "tokenizer.json", count=8*1024*1024)
    tokenizer = tokenizers.Tokenizer.from_file(str(out / "tokenizer.json"))
    texts = ["The sky is blue.", "A small computer can share useful work."]
    sequences = [tokenizer.encode(text, add_special_tokens=False).ids for text in texts]
    if any(not 1 <= len(s) <= 32 for s in sequences):
        raise ValueError("sequence token limit")
    ids = sorted({i for s in sequences for i in s})
    embedding_desc, tables = bundle("embeddings", ["selected_embeddings"], [[len(ids), 2048]],
        [b"".join(raw("model.embed_tokens.weight", [50304, 2048], f"embedding-{i}", i) for i in ids)])
    table = tables[0]
    del tables
    root = "model.layers.0."
    projection_names = [root+"self_attn."+p+"_proj.weight" for p in ("q", "k", "v", "o")]
    projection_desc, weights = extract("attention", projection_names, [[2048, 2048]]*4)
    norm_names = [root+n+".weight" for n in ("input_layernorm", "post_attention_layernorm",
                                             "self_attn.q_norm", "self_attn.k_norm")]
    norm_desc, norms = extract("norms", norm_names, [[2048]]*4)
    # OlmoeConfig default in pinned Transformers c2820c94916e34baf4486accae74760972183a2f.
    epsilon = 1e-5

    def norm(x, weight):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True)+epsilon) * weight

    phases, samples = [], []
    router_desc, router_weights = reuse(old["router"], "router.safetensors")
    for label, text, tokens in zip(("text-a", "text-b"), texts, sequences):
        before = time.perf_counter()
        with torch.inference_mode():
            x = table[[ids.index(i) for i in tokens]]
            normalized = norm(x, norms[0])
            q = norm(F.linear(normalized, weights[0]), norms[2])
            k = norm(F.linear(normalized, weights[1]), norms[3])
            v = F.linear(normalized, weights[2])
            q, k, v = [t.reshape(len(tokens), 16, 128).transpose(0, 1) for t in (q, k, v)]
            inv = 1.0 / (10000.0 ** (torch.arange(0, 128, 2).float()/128))
            freq = torch.outer(torch.arange(len(tokens)).float(), inv)
            angle = torch.cat((freq, freq), dim=-1)
            def rotary(t):
                return t*angle.cos() + torch.cat((-t[..., 64:], t[..., :64]), -1)*angle.sin()
            q, k = rotary(q), rotary(k)
            scores = q @ k.transpose(-1, -2) / math.sqrt(128)
            scores.masked_fill_(torch.ones(len(tokens), len(tokens), dtype=torch.bool).triu(1), -float("inf"))
            context = (scores.softmax(-1, dtype=torch.float32) @ v).transpose(0, 1).reshape(len(tokens), 2048)
            attention = F.linear(context, weights[3])
            residual = x+attention
            hidden = norm(residual, norms[1])
            last = hidden[-1]
            probabilities = F.linear(last, router_weights[0]).softmax(-1)
            selected = sorted(range(64), key=lambda i: (-probabilities[i].item(), i))[:8]
        phases.append(dict(name=label, text=text, tokens=tokens,
                           embedding=x.flatten().tolist(), normalized=normalized.flatten().tolist(),
                           attention=attention.flatten().tolist(), residual=residual.flatten().tolist(),
                           hidden=hidden.flatten().tolist(), reference_seconds=time.perf_counter()-before))
        samples.append(dict(name=label, input=last.tolist(), _input=last.clone(), _output=torch.zeros(2048),
                            routes=[dict(expert=i, weight=probabilities[i].item()) for i in selected],
                            reference_kernel_aggregate_seconds=0.))
    del weights, norms, table, router_weights
    experts = {}
    for expert_id in sorted({r["expert"] for s in samples for r in s["routes"]}):
        filename = f"expert-{expert_id}.safetensors"
        if str(expert_id) in old["experts"]:
            desc, ws = reuse(old["experts"][str(expert_id)], filename)
        else:
            names = [PREFIX+f"experts.{expert_id}.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")]
            desc, ws = extract(f"expert-{expert_id}", names, [[1024,2048],[1024,2048],[2048,1024]])
        experts[str(expert_id)] = desc
        for sample in samples:
            selected = next((r for r in sample["routes"] if r["expert"] == expert_id), None)
            if selected:
                before = time.perf_counter()
                with torch.inference_mode():
                    x = sample["_input"]
                    sample["_output"] += F.linear(F.silu(F.linear(x, ws[0]))*F.linear(x, ws[1]), ws[2])*selected["weight"]
                sample["reference_kernel_aggregate_seconds"] += time.perf_counter()-before
        del ws
        print(f"Verified source expert {expert_id}", flush=True)
    for sample in samples:
        sample["output"] = sample.pop("_output").tolist()
        del sample["_input"]
    (out / "attention.json").write_text(json.dumps(dict(schema="first-attention-v1", model=MODEL,
        revision=REVISION, epsilon=epsilon, embedding_ids=ids, embeddings=embedding_desc,
        attention=projection_desc, norms=norm_desc, samples=phases), indent=2))
    (out / "oracle.json").write_text(json.dumps(dict(schema="sparse-block-v1", model=MODEL,
        revision=REVISION, license="Apache-2.0", torch=torch.__version__, torch_threads=1,
        tokenizers=tokenizers.__version__, input_scope="last token after real first attention and postnorm",
        source_dtype="BF16", execution_dtype="F32", normalization="full-softmax", top_k=8,
        router=router_desc, experts=experts, samples=samples), indent=2))
    summary = dict(seconds=time.perf_counter()-started, tokens=list(map(len, sequences)),
                   unique_experts=len(experts), download_bytes=sum(r["bytes"] for r in records),
                   download_seconds=sum(r["seconds"] for r in records))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
