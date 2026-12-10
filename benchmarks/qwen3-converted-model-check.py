"""Development-only (ADR 0098 step 4): a tiny Qwen3-MoE through the converter and the native loader, against the Hugging Face implementation.

For each variant: `qwen3-tiny-oracle.py` writes a random tiny model in the layout Qwen publishes and the logits of `transformers`;
`full_checkpoint.prepare.build` converts it with a spec read from its config (a test model, not pinned); the `compare-converted-model` example of
mesh-peer opens the converted directory with the loader the resident binaries use (`MESH_MOE_TEST_MODEL=1`) and runs the stack, the head and the
catalog's experts, as one prefill and then token by token. One line of JSON for each variant.

Needs `torch`, `transformers` and `tokenizers` for the Python that runs this (an ignored local environment) and `cargo` for the example: either on
this machine, or inside WSL when `MESH_WSL_CARGO` names a script there that runs `cargo "$@"` (the paths are then given as /mnt/c/...).
"""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "cloud-pilot"))
from full_checkpoint import models, prepare  # noqa: E402
from tokenizers import Tokenizer, models as tk_models  # noqa: E402

wsl_cargo = os.environ.get("MESH_WSL_CARGO")


def native(path):
    """The path as the machine that runs cargo names it."""
    return "/mnt/c/" + path.as_posix()[3:] if wsl_cargo else str(path)


def main():
    variants = sys.argv[1:] or ["base", "full_softmax", "narrow_heads", "many_experts", "long"]
    work = Path(os.environ.get("MESH_CHECK_WORK", root / ".local-lab"))
    results = []
    for variant in variants:
        src, out = work / f"qwen3-e2e-{variant}-src", work / f"qwen3-e2e-{variant}-out"
        for d in (src, out):
            shutil.rmtree(d, ignore_errors=True)
        made = subprocess.run([sys.executable, str(root / "benchmarks/qwen3-tiny-oracle.py"), "--output", str(src), "--seed", "7", "--variant", variant],
                              capture_output=True, text=True)
        if made.returncode:
            raise SystemExit(f"{variant}: the oracle failed: {made.stderr[-500:]}")
        shard = src / "model.safetensors"
        data = shard.read_bytes()
        header = json.loads(data[8:8 + struct.unpack_from("<Q", data)[0]])
        (src / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: shard.name for k in header if k != "__metadata__"})))
        config = json.loads((src / "config.json").read_text())
        vocab = {f"{chr(97 + i % 26)}{i // 26}": i for i in range(config["vocab_size"])}
        Tokenizer(tk_models.BPE(vocab=vocab, merges=[])).save(str(src / "tokenizer.json"))
        manifest = dict(files=[dict(kind="checkpoint", name=shard.name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())])
        prepare.build(src, out, manifest, models.unpinned_from_config(config))
        example = ["run", "-q", "-p", "mesh-peer", "--features", "model-generation,faer-cpu", "--example", "compare-converted-model", "--locked", "--offline",
                   "--", native(out), native(src / "reference.json")]
        command = (["wsl", "-d", "Ubuntu-22.04", "-u", "root", "--", "env", "MESH_MOE_TEST_MODEL=1", "bash", wsl_cargo] if wsl_cargo
                   else ["env", "MESH_MOE_TEST_MODEL=1", "cargo"]) + example
        ran = subprocess.run(command, capture_output=True, text=True, cwd=root)
        if ran.returncode:
            raise SystemExit(f"{variant}: the engine failed: {ran.stderr[-800:]}")
        result = json.loads(ran.stdout)
        result["variant"] = variant
        results.append(result)
        print(json.dumps(result), flush=True)
        for d in (src, out):
            shutil.rmtree(d, ignore_errors=True)
    return results


if __name__ == "__main__":
    main()
