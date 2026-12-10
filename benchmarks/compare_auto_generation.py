"""Offline admission of matched reference/faer/Auto cloud generation records.

Does not launch resources, read model weights or claim independent gold.
"""
import json
import math
from pathlib import Path
import statistics
import sys


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def compare(reference, faer, auto):
    docs = (reference, faer, auto)
    for d, policy in zip(docs, ("reference", "faer", "auto")):
        require(d["schema"] == "mesh-cloud-generation-v1" and d["dispatch"] == "local", "local generation only")
        require(d["cpu_backend"] == policy and d["kernel_threads"] == 1, "policy/threads")
        require(d["catalog_model_id"] == reference["catalog_model_id"] and len(d["catalog_model_id"]) == 64, "catalog identity")
        require(d["prompt_tokens"] == reference["prompt_tokens"], "prompt work changed")
        require(d["cache_budget_bytes"] == reference["cache_budget_bytes"], "cache budgets differ")
        require(d["generated_tokens"] == reference["generated_tokens"], "greedy tokens differ")
        require(d["route_trace"] == reference["route_trace"] and d["route_trace"], "expert routes differ")
        require(1 <= len(d["steps"]) <= 4 and len(d["steps"]) == len(reference["steps"]), "prediction count")
        require(len(d["generated_tokens"]) == len(d["steps"]), "token/step count")
        require(math.isfinite(d["wall_ms"]) and d["wall_ms"] > 0, "generation clock")
        for i, step in enumerate(d["steps"]):
            require(step["step"] == i and step["token"] == d["generated_tokens"][i], "step identity")
            require(math.isfinite(step["wall_ms"]) and step["wall_ms"] >= 0, "prediction clock")
            require(step["logits"] and all(math.isfinite(x) for x in step["logits"]), "invalid logits")
    require(faer["dense_backend"] == auto["dense_backend"] == "Faer", "dense kernels must match")
    require(faer["selected_expert_backend"] == "F32(Faer)", "unexpected faer expert kernel")
    require(auto["selected_expert_backend"] == "OriginalBf16(Auto)", "Auto did not select original BF16; inspect manifest/CPU")
    errors = []
    for d in (faer, auto):
        count, maximum, failures = 0, 0.0, 0
        for gold, actual in zip(reference["steps"], d["steps"]):
            require(len(gold["logits"]) == len(actual["logits"]), "logit shape changed")
            for x, y in zip(gold["logits"], actual["logits"]):
                error = abs(x-y)
                maximum = max(maximum, error)
                failures += error > 1e-4 + 2e-4*abs(x)
                count += 1
        errors.append(dict(policy=d["cpu_backend"], logits=count, max_abs=maximum, violations=failures))
    return dict(schema="mesh-auto-generation-comparison-v1", passed=all(e["violations"] == 0 for e in errors),
                accuracy=errors, faer_over_auto=faer["wall_ms"]/auto["wall_ms"],
                first_prediction_ms={d["cpu_backend"]: d["steps"][0]["wall_ms"] for d in docs},
                subsequent_prediction_median_ms={d["cpu_backend"]: statistics.median([s["wall_ms"] for s in d["steps"][1:]]) if len(d["steps"]) > 1 else None for d in docs},
                limitation="Native serial reference, not independent gold. First prediction includes prefill. One triplet cannot establish speedup. Equal cache budget may produce different residency/misses.")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: compare_auto_generation.py REFERENCE.json FAER.json AUTO.json")
    result = compare(*(json.loads(Path(p).read_text(encoding="utf-8-sig")) for p in sys.argv[1:]))
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
