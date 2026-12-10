"""Development-only (ADR 0098 step 5): the model at the real sizes with synthetic weights, on this machine, before a paid campaign.

The first Qwen3-30B-A3B campaign (2026-11-05) failed at the start of the owners: a file that the tiny tests never made large (catalog.json, 1.5 MB for 6,144
experts) was over its limit. A tiny model cannot show what the count and the width of the real one do. This script writes a checkpoint with the **dimensions of
Qwen3-30B-A3B** (48 layers, 128 experts, hidden size 2048, 32 and 4 heads of 128, vocabulary 151,936, the tokenizer of the model) and **synthetic** weights, with
experts a few rows wide so that it is 3.7 GB and not 61: the dense matrices, the embedding table and the head are full size, the number of experts and files too.
It converts it with the converter of the campaign and opens it with the loader of the resident binaries; with `owner` it starts the owner of one node of a ring of sixteen
on the files that node would receive and checks what the cloud job checks of its first report. No real weight is involved.

    python benchmarks/qwen3-scale-rehearsal.py generate WORK     # the source checkpoint (3.7 GB of synthetic weights)
    python benchmarks/qwen3-scale-rehearsal.py convert WORK      # prepare.build with a spec read from its config
    python benchmarks/qwen3-scale-rehearsal.py shard WORK        # the head rows and the files of node 0 of a ring of sixteen, as `receive` leaves them
    python benchmarks/qwen3-scale-rehearsal.py ring WORK 8       # the files of a ring of 4, 8 or 16 nodes for qwen3-scale-user.py (run on Windows: links are fast there)

Needs numpy and the Qwen3 tokenizer.json (benchmarks/qwen3-tokenizer-check.py writes it). The examples are then run with `MESH_MOE_TEST_MODEL=1` (see ADR 0098).
"""
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "cloud-pilot"))
sys.path.insert(0, str(root / "cloud-pilot/full_checkpoint"))
from full_checkpoint import models, prepare  # noqa: E402

EXPERT = 8   # rows of an expert (768 in the model): the experts are a few KB, their number is the model's
CONFIG = {
    "architectures": ["Qwen3MoeForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 151643, "decoder_sparse_step": 1,
    "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu", "hidden_size": 2048, "initializer_range": 0.02, "intermediate_size": 6144,
    "max_position_embeddings": 40960, "max_window_layers": 48, "mlp_only_layers": [], "model_type": "qwen3_moe", "moe_intermediate_size": EXPERT,
    "norm_topk_prob": True, "num_attention_heads": 32, "num_experts": 128, "num_experts_per_tok": 8, "num_hidden_layers": 48, "num_key_value_heads": 4,
    "output_router_logits": False, "rms_norm_eps": 1e-06, "rope_scaling": None, "rope_theta": 1000000.0, "router_aux_loss_coef": 0.001, "sliding_window": None,
    "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True, "use_sliding_window": False, "vocab_size": 151936}
CHUNK = 1 << 23


def tensors():
    h, vocab, q, kv, e = 2048, 151936, 4096, 512, 128
    out = {"model.embed_tokens.weight": ([vocab, h], 0.5), "model.norm.weight": ([h], None), "lm_head.weight": ([vocab, h], 0.02)}
    for layer in range(48):
        p = f"model.layers.{layer}."
        out[p + "input_layernorm.weight"] = ([h], None)
        out[p + "post_attention_layernorm.weight"] = ([h], None)
        out[p + "self_attn.q_norm.weight"] = ([128], None)
        out[p + "self_attn.k_norm.weight"] = ([128], None)
        out[p + "self_attn.q_proj.weight"] = ([q, h], 0.022)
        out[p + "self_attn.k_proj.weight"] = ([kv, h], 0.022)
        out[p + "self_attn.v_proj.weight"] = ([kv, h], 0.022)
        out[p + "self_attn.o_proj.weight"] = ([h, q], 0.015)
        out[p + "mlp.gate.weight"] = ([e, h], 0.05)
        for k in range(e):
            out[p + f"mlp.experts.{k}.gate_proj.weight"] = ([EXPERT, h], 0.05)
            out[p + f"mlp.experts.{k}.up_proj.weight"] = ([EXPERT, h], 0.05)
            out[p + f"mlp.experts.{k}.down_proj.weight"] = ([h, EXPERT], 0.05)
    return out


def bf16_words(rng, count, scale):
    """`count` BF16 words: ones with a little noise for a norm (scale None), normal values of that deviation otherwise."""
    done = 0
    while done < count:
        n = min(CHUNK, count - done)
        x = rng.standard_normal(n, dtype=np.float32) * (0.1 if scale is None else scale)
        if scale is None:
            x += 1.0
        yield (x.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        done += n


def shard_of(name):
    """Sixteen shards as the real checkpoint has them (its headers are 150 KB, not the 2 MB of one file): three layers each, the table in the first, the final norm and the head in the last."""
    if name.startswith("model.layers."):
        return int(name.split(".")[2]) // 3
    return 0 if name == "model.embed_tokens.weight" else 15


def generate(work):
    src = work / "source"
    src.mkdir(parents=True)
    spec = tensors()
    rng = np.random.default_rng(7)
    weight_map, total = {}, 0
    for index in range(16):
        names = [n for n in spec if shard_of(n) == index]
        views, offset = {}, 0
        for name in names:
            shape = spec[name][0]
            size = int(np.prod(shape)) * 2
            views[name] = dict(dtype="BF16", shape=shape, data_offsets=[offset, offset + size])
            offset += size
        header = json.dumps(views, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        shard = src / ("model-%05d-of-00016.safetensors" % (index + 1))
        with shard.open("wb") as stream:
            stream.write(struct.pack("<Q", len(header)))
            stream.write(header)
            for name in names:
                shape, scale = spec[name]
                for chunk in bf16_words(rng, int(np.prod(shape)), scale):
                    stream.write(chunk)
        weight_map.update({n: shard.name for n in names})
        total += shard.stat().st_size
    (src / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=weight_map)))
    (src / "config.json").write_text(json.dumps(CONFIG))
    shutil.copyfile(root / ".local-lab/qwen3-tokenizer/tokenizer.json", src / "tokenizer.json")
    print(json.dumps(dict(tensors=len(spec), shards=16, bytes=total)))


def convert(work):
    src, out = work / "source", work / "converted"
    files = []
    for shard in sorted(src.glob("model-*.safetensors")):
        digest = hashlib.sha256()
        with shard.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 ** 2), b""):
                digest.update(block)
        files.append(dict(kind="checkpoint", name=shard.name, bytes=shard.stat().st_size, sha256=digest.hexdigest()))
    manifest = dict(files=files)
    # The real tokenizer: the spec carries its digest, as the pinned model's does.
    spec = models.unpinned_from_config(CONFIG, tokenizer_sha256=models.QWEN3_30B_A3B.tokenizer_sha256)
    result = prepare.build(src, out, manifest, spec)
    print(json.dumps(result))


def shard(work):
    import resident_job as job
    full = work / "converted"
    job.write_head_rows(full, vocabulary=151936, cols=2048, parts=16)
    m = job.model_of(dict(model="qwen3-30b-a3b"))
    names = job.shard_members(full, 0, True, 16)
    target = work / "node0"
    target.mkdir()
    for name in names:
        os.link(full / name, target / name)
    experts = [n for n in names if n.startswith("expert-")]
    print(json.dumps(dict(files=len(names), experts=len(experts), expected_experts=len([i for i in range(m.total_experts) if i % 16 in (0, 15)]))))


def ring(work, owners="8"):
    """The files of a ring of 4, 8 or 16 nodes (the head cut in that many ranges, the files of each node linked from the converted model), for qwen3-scale-user.py.
    Run it on Windows: hard links made from WSL on this drive cost 6 to 8 minutes a node, from Windows a second."""
    import resident_job as job
    owners = int(owners)
    m = job.model_of(dict(model="qwen3-30b-a3b"))
    full, target = work / "converted", work / ("ring%d" % owners)
    target.mkdir(exist_ok=True)
    for path in sorted(full.iterdir()):
        if path.is_file() and not path.name.startswith("head-rows") and not (target / path.name).exists():
            os.link(path, target / path.name)
    if not (target / "head-rows.json").is_file():
        job.write_head_rows(target, vocabulary=m.vocab, cols=m.hidden, parts=owners)
    for k in range(owners):
        node = work / ("ring%d-node%d" % (owners, k))
        node.mkdir(exist_ok=True)
        for name in job.shard_members(target, k, False, owners):
            if not (node / name).exists():
                os.link(target / name, node / name)
    print(json.dumps(dict(owners=owners, files_per_node=len(list((work / ("ring%d-node0" % owners)).iterdir())))))


if __name__ == "__main__":
    command, work = sys.argv[1], Path(sys.argv[2])
    {"generate": generate, "convert": convert, "shard": shard, "ring": ring}[command](work, *sys.argv[3:])
