"""Development-only (ADR 0098 step 5): the tokenizer of Qwen3-30B-A3B, the one file of the model that the loader reads whole and that no check has seen yet.

Reads `tokenizer.json` (11 MB, not a weight) from the pinned revision, checks its SHA-256 against the one the loader and the sources pin, and writes it with the
ids that the Python `tokenizers` library gives for a set of texts (the three prompts of the campaign, others, accents, code, emoji). `compare-qwen3-tokenizer`
(crates/mesh-model/examples) gives the native side. Needs `tokenizers`; network access to huggingface.co.
"""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer

REVISION = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
TEXTS = ["The capital of France is", "Rust is a programming language", "One plus one equals", "Water boils at a temperature of", "In 1969 the first humans",
         "The largest planet in the solar system is", "Photosynthesis is the process by which", "A binary search tree is a data structure",
         "Café, naïve: déjà vu — über.", "fn main() { println!(\"Hello, world\"); }", "日本語のテキスト", "emoji \U0001F600 and tabs\tand  two  spaces", "x" * 40, ""]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    url = "https://huggingface.co/Qwen/Qwen3-30B-A3B/resolve/%s/tokenizer.json" % REVISION
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("the tokenizer is not the pinned one")
    (args.output / "tokenizer.json").write_bytes(data)
    tokenizer = Tokenizer.from_str(data.decode())
    cases = [dict(text=t, ids=tokenizer.encode(t, add_special_tokens=False).ids) for t in TEXTS]
    (args.output / "reference.json").write_text(json.dumps(dict(tokenizer_sha256=SHA256, revision=REVISION, cases=cases)))
    print(json.dumps(dict(cases=len(cases), tokens=sum(len(c["ids"]) for c in cases), first=cases[0]["ids"])))


if __name__ == "__main__":
    main()
