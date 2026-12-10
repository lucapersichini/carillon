"""Development-only range extraction and independent PyTorch CPU oracle.

No production Python dependency. Fetches one pretrained expert and the router;
does not instantiate a Transformer or evaluate natural token activations.
"""
import argparse
import json
from pathlib import Path
import struct
import time

from olmoe_range_common import MODEL, REVISION, SHARD, PREFIX, digest, fetch_artifact

NAMES = [PREFIX + "experts.0." + part + ".weight" for part in
         ("gate_proj", "up_proj", "down_proj")] + [PREFIX + "gate.weight"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="new dedicated directory; existing evidence is never overwritten")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    records = []

    def fetch(*args, **kwargs):
        return fetch_artifact(out, records, *args, **kwargs)

    card = fetch("README.md", "README.md").decode()
    if "license: apache-2.0" not in card.split("---", 2)[1]:
        raise ValueError("unexpected pinned model license")
    config = json.loads(fetch("config.json", "config.json"))
    expected_config = dict(model_type="olmoe", hidden_size=2048, intermediate_size=1024,
                           num_experts=64, num_experts_per_tok=8, norm_topk_prob=False)
    if any(config.get(k) != v for k, v in expected_config.items()):
        raise ValueError("unexpected pinned model architecture")
    index = json.loads(fetch("model.safetensors.index.json", "index.json"))
    if any(index["weight_map"].get(n) != SHARD for n in NAMES):
        raise ValueError("selected tensors are not in the expected shard")
    length = struct.unpack("<Q", fetch(SHARD, "prefix.bin", 0, 8))[0]
    if not 2 <= length <= 1024 * 1024:
        raise ValueError("header limit exceeded")
    header = json.loads(fetch(SHARD, "header.json", 8, length))
    tensors = {}
    data_parts = []
    offset = 0
    expected_shapes = [[1024, 2048], [1024, 2048], [2048, 1024], [64, 2048]]
    for i, (name, shape) in enumerate(zip(NAMES, expected_shapes)):
        info = header[name]
        start, end = info["data_offsets"]
        elements = shape[0] * shape[1]
        if info["dtype"] != "BF16" or info["shape"] != shape or end - start != elements * 2:
            raise ValueError("unexpected tensor dtype/shape/length")
        raw = fetch(SHARD, f"tensor-{i}.bin", 8 + length + start, end - start)
        tensors[name] = dict(dtype="BF16", shape=shape, data_offsets=[offset, offset + len(raw)])
        data_parts.append(raw)
        offset += len(raw)
    tensors["__metadata__"] = dict(source=MODEL, revision=REVISION, scope="layer0-expert0-and-router")
    bundle_header = json.dumps(tensors, separators=(",", ":")).encode()
    bundle_header += b" " * (-len(bundle_header) % 8)
    bundle = struct.pack("<Q", len(bundle_header)) + bundle_header + b"".join(data_parts)
    (out / "expert.safetensors").write_bytes(bundle)

    import torch  # Development oracle only; existing local CPU installation.
    import torch.nn.functional as F
    torch.set_num_threads(1)
    weights = [torch.frombuffer(bytearray(p), dtype=torch.bfloat16).reshape(s).float()
               for p, s in zip(data_parts, expected_shapes)]
    samples = []
    for label, values in [
        ("zero", [0.] * 2048),
        ("pattern", [((i * 17) % 101 - 50) / 50 for i in range(2048)]),
        ("small", [((i * 13) % 67 - 33) / 330 for i in range(2048)]),
    ]:
        x = torch.tensor(values, dtype=torch.float32)
        before = time.perf_counter()
        with torch.inference_mode():
            y = F.linear(F.silu(F.linear(x, weights[0])) * F.linear(x, weights[1]), weights[2])
            probabilities = F.softmax(F.linear(x, weights[3]), dim=-1, dtype=torch.float32)
            # Ascending IDs for ties, same declared policy as Rust; topk tie IDs unspecified upstream.
            selected = sorted(range(64), key=lambda i: (-probabilities[i].item(), i))[:8]
        samples.append(dict(name=label, input=x.tolist(), output=y.tolist(),
                            routes=[dict(expert=i, weight=probabilities[i].item()) for i in selected],
                            reference_seconds=time.perf_counter() - before))
    result = dict(model=MODEL, revision=REVISION, license="Apache-2.0", torch=torch.__version__,
                  torch_threads=1, source_dtype="BF16", execution_dtype="F32",
                  bundle_sha256=digest(bundle), bundle_bytes=len(bundle), names=NAMES,
                  input_scope="artificial deterministic vectors, not captured Transformer activations",
                  normalization="full-softmax", samples=samples)
    (out / "oracle.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
