"""Development-only real top8 sparse block oracle on two artificial inputs."""
import argparse
import json
from pathlib import Path
import struct
import time
from olmoe_range_common import MODEL, REVISION, SHARD, PREFIX, digest, fetch_artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new dedicated evidence directory")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    records = []

    def fetch(*args, **kwargs):
        return fetch_artifact(out, records, *args, **kwargs)

    card = fetch("README.md", "README.md").decode()
    if "license: apache-2.0" not in card.split("---", 2)[1]:
        raise ValueError("unexpected model license")
    config = json.loads(fetch("config.json", "config.json"))
    for key, value in dict(model_type="olmoe", hidden_size=2048, intermediate_size=1024,
                           num_experts=64, num_experts_per_tok=8, norm_topk_prob=False).items():
        if config.get(key) != value:
            raise ValueError(f"unexpected configuration: {key}")
    index = json.loads(fetch("model.safetensors.index.json", "index.json"))["weight_map"]
    header_size = struct.unpack("<Q", fetch(SHARD, "prefix.bin", 0, 8))[0]
    if not 2 <= header_size <= 1024 * 1024:
        raise ValueError("header too large")
    header = json.loads(fetch(SHARD, "header.json", 8, header_size))

    def extract(names, shapes, stem):
        views, parts, offset = {}, [], 0
        for i, (name, shape) in enumerate(zip(names, shapes)):
            if index.get(name) != SHARD:
                raise ValueError("unexpected shard placement")
            info = header[name]
            start, end = info["data_offsets"]
            if info["dtype"] != "BF16" or info["shape"] != shape or end - start != shape[0]*shape[1]*2:
                raise ValueError("unexpected tensor layout")
            raw = fetch(SHARD, f"{stem}-tensor-{i}.bin", 8+header_size+start, end-start)
            views[name] = dict(dtype="BF16", shape=shape, data_offsets=[offset, offset+len(raw)])
            parts.append(raw)
            offset += len(raw)
        views["__metadata__"] = dict(source=MODEL, revision=REVISION, scope=stem)
        encoded = json.dumps(views, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        bundle = struct.pack("<Q", len(encoded)) + encoded + b"".join(parts)
        filename = f"{stem}.safetensors"
        (out / filename).write_bytes(bundle)
        descriptor = dict(file=filename, sha256=digest(bundle), bytes=len(bundle), names=names)
        weights = [torch.frombuffer(bytearray(p), dtype=torch.bfloat16).reshape(s).float()
                   for p, s in zip(parts, shapes)]
        return descriptor, weights

    router_info, router_parts = extract([PREFIX+"gate.weight"], [[64,2048]], "router")
    router = router_parts[0]
    del router_parts
    samples = []
    for label, values in [
        ("pattern", [((i*17)%101-50)/50 for i in range(2048)]),
        ("small", [((i*13)%67-33)/330 for i in range(2048)]),
    ]:
        x = torch.tensor(values, dtype=torch.float32)
        probabilities = F.softmax(F.linear(x, router), dim=-1, dtype=torch.float32)
        selected = sorted(range(64), key=lambda i: (-probabilities[i].item(), i))[:8]
        samples.append(dict(name=label, _input=x, _output=torch.zeros(2048), input=x.tolist(),
                            routes=[dict(expert=i, weight=probabilities[i].item()) for i in selected],
                            reference_kernel_aggregate_seconds=0.))
    selected_ids = sorted({r["expert"] for s in samples for r in s["routes"]})
    experts = {}
    for expert_id in selected_ids:
        names = [PREFIX+f"experts.{expert_id}.{part}.weight" for part in ("gate_proj","up_proj","down_proj")]
        info, weights = extract(names, [[1024,2048],[1024,2048],[2048,1024]], f"expert-{expert_id}")
        experts[str(expert_id)] = info
        for sample in samples:
            selection = next((r for r in sample["routes"] if r["expert"] == expert_id), None)
            if selection is None:
                continue
            before = time.perf_counter()
            with torch.inference_mode():
                x = sample["_input"]
                y = F.linear(F.silu(F.linear(x,weights[0])) * F.linear(x,weights[1]), weights[2])
                sample["_output"] += y * selection["weight"]
            sample["reference_kernel_aggregate_seconds"] += time.perf_counter()-before
        del weights
        (out / "extraction-progress.json").write_text(json.dumps(experts, indent=2))
        print(f"Extracted expert {expert_id} ({len(experts)}/{len(selected_ids)})", flush=True)
    for sample in samples:
        sample["output"] = sample.pop("_output").tolist()
        del sample["_input"]
    result = dict(schema="sparse-block-v1", model=MODEL, revision=REVISION, license="Apache-2.0",
                  torch=torch.__version__, torch_threads=1, input_scope="artificial deterministic inputs",
                  source_dtype="BF16", execution_dtype="F32", normalization="full-softmax",
                  top_k=8, router=router_info, experts=experts, samples=samples)
    (out / "oracle.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(unique_experts=len(experts), samples=len(samples),
                          expert_calls=sum(len(s["routes"]) for s in samples))))


if __name__ == "__main__":
    main()
