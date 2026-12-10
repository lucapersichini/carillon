"""PERF-351: HOW MUCH OF THE NODE FILES OF A RING OF 16 IS THE SAME BYTES AGAIN. Reads every file of a folder (`node-NN-of-MM.bundle`, `qwen36-ring-bundle`), array by array in the order the loader takes them, and
compares the arrays of the nodes by their hash. Then it carries the shares of each array that it found (what a node holds of it, and how many different ones the nodes hold) to the sizes of the real model
(Qwen3.6-35B-A3B, its published config), whose own files need not be at hand; the total it makes for the real files can be held against their measured size.

    python qwen36-standin.py STANDIN_DIR
    cargo run --release -p mesh-model --example qwen36-ring-bundle -- STANDIN_DIR FILES_DIR --nodes 16
    python qwen36-node-files-duplicates.py FILES_DIR
"""

import hashlib
import json
import pathlib
import struct
import sys

REAL = {"vocab": 248_320, "hidden": 2048, "heads": 16, "kv_heads": 2, "head_dim": 256, "key_heads": 16, "value_heads": 32, "key_dim": 128, "value_dim": 128, "conv_kernel": 4,
        "experts": 256, "width": 512, "shared_width": 512, "blocks": "LLLF" * 10}
WORDS, FLOATS = 2, 4


def arrays(c, blocks, draft):
    """The arrays of a node's file in order: (where it is, its name, bytes of a value, values in the WHOLE model of config `c`)."""
    h, v = c["hidden"], c["vocab"]
    channels, values = 2 * c["key_heads"] * c["key_dim"] + c["value_heads"] * c["value_dim"], c["value_heads"] * c["value_dim"]
    q, kv = c["heads"] * c["head_dim"], c["kv_heads"] * c["head_dim"]
    e, w, s = c["experts"], c["width"], c["shared_width"]

    def layer(where, block):
        yield where, "norm", FLOATS, h
        yield where, "experts_norm", FLOATS, h
        if block == "L":
            for name, size, n in (("in_qkv", WORDS, channels * h), ("in_z", WORDS, values * h), ("in_a", WORDS, c["value_heads"] * h), ("in_b", WORDS, c["value_heads"] * h),
                                  ("conv", FLOATS, channels * c["conv_kernel"]), ("a_log", FLOATS, c["value_heads"]), ("dt_bias", FLOATS, c["value_heads"]), ("out_norm", FLOATS, c["value_dim"]),
                                  ("out", WORDS, h * values)):
                yield where, "linear " + name, size, n
        else:
            for name, size, n in (("q", WORDS, 2 * q * h), ("k", WORDS, kv * h), ("v", WORDS, kv * h), ("o", WORDS, h * q), ("q_norm", FLOATS, c["head_dim"]), ("k_norm", FLOATS, c["head_dim"])):
                yield where, "full " + name, size, n
        for name, size, n in (("router", WORDS, e * h), ("gate_up", WORDS, e * 2 * w * h), ("down", WORDS, e * h * w), ("shared_gate", WORDS, s * h), ("shared_up", WORDS, s * h),
                              ("shared_down", WORDS, h * s), ("shared_scalar", FLOATS, h)):
            yield where, "experts " + name, size, n

    yield "tables", "embedding table", WORDS, v * h
    yield "tables", "final norm", FLOATS, h
    yield "tables", "output head", WORDS, v * h
    for i, block in enumerate(blocks):
        yield from layer(f"layer {i}", block)
    if draft:
        yield "draft head", "embedding_norm", FLOATS, h
        yield "draft head", "hidden_norm", FLOATS, h
        yield "draft head", "join", WORDS, 2 * h * h
        yield from layer("draft head", "F")
        yield "draft head", "norm", FLOATS, h


def read(path):
    """The header of a node's file and, for every array, its count of values and the hash of its bytes."""
    with open(path, "rb") as f:
        assert f.read(8) == b"MESHQ36\x01", path
        header = json.loads(f.read(struct.unpack("<I", f.read(4))[0]))
        found = []
        for where, name, size, _ in arrays(header, header["blocks"], header.get("draft_head", False)):
            count = struct.unpack("<Q", f.read(8))[0]
            data = f.read(count * size)
            assert len(data) == count * size, (path, where, name)
            found.append((count, hashlib.sha256(data).hexdigest()))
        assert f.read() == b"MESHQ36.", path
    return header, found


def main():
    paths = sorted(pathlib.Path(sys.argv[1]).glob("node-*.bundle"))
    files = [read(p) for p in paths]
    header = files[0][0]
    nodes = header["nodes"]
    assert len(files) == nodes, "every file of the ring"
    mine = list(arrays(header, header["blocks"], header.get("draft_head", False)))
    # what a node holds of every array (a fraction of the whole) and how many different ones the nodes hold, by where in a layer it is
    shape = {}
    for k, (where, name, _, whole) in enumerate(mine):
        counts = {f[1][k][0] for f in files}
        assert len(counts) == 1, (where, name, counts)
        key = (where == "draft head", name)
        part, different = counts.pop() / whole, len({f[1][k][1] for f in files})
        # random weights: two nodes' arrays are equal only where the file holds the same part of the model
        assert shape.setdefault(key, (part, different)) == (part, different), (where, name, shape[key], (part, different))
    print(f"{nodes} files of {sum(p.stat().st_size for p in paths) / 1e9:.2f} GB, split attention {header.get('split_attention')}, split embedding {header.get('split_embedding')}")
    total, once, rows = 0, 0, {}
    for where, name, size, whole in arrays(REAL, REAL["blocks"], header.get("draft_head", False)):
        part, different = shape[(where == "draft head", name)]
        bytes_a_node = round(whole * part) * size
        group = "draft head" if where == "draft head" else name if where == "tables" else name.split()[0] + " " + ("expert weights" if name.startswith("experts") else "attention")
        row = rows.setdefault(group, [0, 0])
        row[0] += bytes_a_node * nodes
        row[1] += bytes_a_node * different
        total += bytes_a_node * nodes
        once += bytes_a_node * different
    print(f"\nthe real model, carried over ({'GB':>2}): in the {nodes} files, and every different array once")
    for group, (held, different) in rows.items():
        print(f"  {group:28} {held / 1e9:7.2f} {different / 1e9:7.2f}")
    print(f"  {'all':28} {total / 1e9:7.2f} {once / 1e9:7.2f}   ({100 * (1 - once / total):.0f}% is the same bytes again)")
    print(f"  one node's file {total / nodes / 1e9:.2f} GB, of which only its own (no other node holds the same) {sum(round(whole * shape[(w == 'draft head', n)][0]) * size for w, n, size, whole in arrays(REAL, REAL['blocks'], header.get('draft_head', False)) if shape[(w == 'draft head', n)][1] == nodes) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
