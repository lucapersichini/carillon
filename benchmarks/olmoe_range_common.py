"""Shared bounded HTTPS range reader for development OLMoE oracles."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

MODEL = "allenai/OLMoE-1B-7B-0924"
REVISION = "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REVISION}"
SHARD = "model-00001-of-00003.safetensors"
PREFIX = "model.layers.0.mlp."


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch_artifact(out, records, name, filename, start=None, count=1024 * 1024,
                   *, record_filename="downloads.json"):
    if Path(record_filename).name != record_filename:
        raise ValueError("noncanonical download journal name")
    target = out / filename
    headers = out / (filename + ".headers")
    url = f"{BASE}/{name}"
    command = ["curl.exe", "--silent", "--show-error", "--fail", "--location",
               "--proto", "=https", "--proto-redir", "=https", "--max-redirs", "5",
               "--max-time", "120", "--max-filesize", str(count),
               "--dump-header", str(headers), "--output", str(target)]
    if start is not None:
        end = start + count - 1
        # Distinct URL prevents intermediary caches from aliasing ranges.
        url += f"?download=true&mesh_range={start}-{end}"
        command += ["--range", f"{start}-{end}"]
    before = time.perf_counter()
    subprocess.run(command + [url], check=True)
    data = target.read_bytes()
    elapsed = time.perf_counter() - before
    if len(data) > count:
        raise ValueError("response exceeds declared bound")
    if start is not None:
        header = headers.read_text(encoding="utf-8").lower()
        if len(data) != count or f"content-range: bytes {start}-{end}/" not in header:
            raise ValueError("server did not honor exact bounded Range request")
    records.append(dict(file=filename, start=start, bytes=len(data),
                        sha256=digest(data), seconds=elapsed))
    # Persist partial/failure progress before the next operation.
    (out / record_filename).write_text(json.dumps(records, indent=2))
    return data
