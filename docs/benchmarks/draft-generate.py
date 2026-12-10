"""Greedy continuations of structured prompts by Qwen3-0.6B, for the simulation of token drafters (PERF-185).
For each prompt (the first 640 tokens of a repository file from a marker on) the model generates 192 tokens greedily, float32, no sampling: the text that the verifier of a speculative pass would produce.
Usage: python -I generate_drafts.py MODEL_DIR REPO_DIR OUT_JSON
"""
import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TOKENS, NEW_TOKENS = 640, 192
# name, kind, path under the repository, a marker in the file where the prompt starts (None: the beginning)
PROMPTS = [
    ("rust_expert", "code", "crates/mesh-engine/src/relu2.rs", None),
    ("rust_speculation", "code", "crates/mesh-model/src/speculation.rs", None),
    ("rust_bench", "code", "apps/mesh-peer/examples/sync-bench.rs", "fn cases(scale: usize)"),
    ("python_budget", "code", "docs/benchmarks/hybrid-70-budget.py", None),
    ("json_census", "data", "docs/benchmarks/nemotron-census-results.json", None),
    ("json_lines", "data", "docs/benchmarks/tls-suites-and-spin-results.txt", "======== RAW: aes256 run 1"),
    ("md_index", "table", "docs/benchmarks/performance-index.md", "## PERF-176 "),
    ("txt_table", "table", "docs/benchmarks/sync-shapes-loopback-results.txt", "======== PARSED"),
    ("adr_structured", "doc", "docs/adr/0101-seventy-tokens-a-second-for-one-user-on-ordinary-pcs-with-the-hybrid.md", "## What is measured"),
    ("prose_adr", "prose", "docs/adr/0099-is-the-chain-through-one-node-the-right-shape-for-a-cpu-ring.md", "## Why"),
]


def main():
    model_dir, repo, out = sys.argv[1], sys.argv[2], sys.argv[3]
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    model.eval()
    results = []
    for name, kind, path, marker in PROMPTS:
        text = open(f"{repo}/{path}", encoding="utf-8", errors="replace").read()
        start = text.find(marker) if marker else 0
        if start < 0:
            raise SystemExit(f"marker {marker!r} not found in {path}")
        ids = tok(text[start:], return_tensors="pt").input_ids[:, :PROMPT_TOKENS]
        started = time.time()
        with torch.no_grad():
            out_ids = model.generate(ids, max_new_tokens=NEW_TOKENS, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = out_ids[0, ids.shape[1] :].tolist()
        results.append({"name": name, "kind": kind, "prompt": ids[0].tolist(), "gen": gen, "preview": tok.decode(gen[:60])})
        print(json.dumps({"name": name, "kind": kind, "prompt_tokens": int(ids.shape[1]), "new_tokens": len(gen), "seconds": round(time.time() - started, 1)}), flush=True)
    json.dump(results, open(out, "w", encoding="utf-8"))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
