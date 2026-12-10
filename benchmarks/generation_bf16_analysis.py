"""Validate authored full-generation evidence without executing a model."""
import json
import math
from pathlib import Path
import statistics
import sys

MODES = ("f32-faer", "bf16", "auto")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def analyze(data):
    require(data["schema"] == "mesh-generation-bf16-v1", "schema")
    require(len(data["cases"]) == 2, "case count")
    result = []
    for c, (n, vocab) in zip(data["cases"], ((128, 512), (512, 8192))):
        require((c["input"], c["hidden"], c["vocabulary"], c["layers"], c["experts_per_layer"], c["top_k"], c["prompt_tokens"], c["new_tokens"]) == (n, 2*n, vocab, 2, 8, 2, 4, 4), "fixture geometry")
        require([a["method"] for a in c["accuracy"]] == list(MODES), "accuracy coverage")
        passed = all(a["pass"] for a in c["accuracy"])
        require(c["pass"] == passed, "case outcome")
        if not passed:
            require(not c["windows"], "timed an inadmissible case")
            result.append({"input":n,"pass":False})
            continue
        tokens = c["accuracy"][0]["tokens"]
        require(len(tokens) == 4, "token count")
        expected_backends = ("F32(Faer)", "OriginalBf16(Auto)", "F32(Faer)" if n == 128 else "OriginalBf16(Auto)")
        for a, backend in zip(c["accuracy"], expected_backends):
            require(a["tokens"] == tokens and a["logit_values"] == 4*vocab, "token/logit identity")
            require(math.isfinite(a["max_abs"]) and 0 <= a["max_abs"] <= 1e-5, "absolute error outside fixed floor")
            require(a["backend"] == backend, "automatic backend selection")
        require(len(c["windows"]) == 30, "window count")
        times = {m: [] for m in MODES}
        for r in range(5):
            order = [MODES[(i+r)%3] for i in range(3)]
            order += order[::-1]
            for slot, mode in enumerate(order):
                w = c["windows"][r*6+slot]
                require((w["round"], w["slot"], w["method"], w["iterations"]) == (r, slot, mode, 2), "window order/count")
                require(math.isfinite(w["per_generation_ms"]) and w["per_generation_ms"] > 0, "clock")
                times[mode].append(w["per_generation_ms"])
        require(len(c["cache"]) == 3, "cache coverage")
        loads = c["cache"][0]["loads"]
        for index, cache in enumerate(c["cache"]):
            weight_bytes = 12*n*(2*n) if index == 0 or (index == 2 and n == 128) else 6*n*(2*n)
            require(cache["loads"] == loads and cache["hits"]+loads == 588 and cache["evictions"] == 0, "cached work changed")
            require(cache["resident_bytes"] == cache["peak_bytes"] == loads*weight_bytes, "resident payload")
        medians = {m: statistics.median(v) for m, v in times.items()}
        result.append({"input":n,"pass":True,"medians_ms":medians,"faer_over_auto":medians["f32-faer"]/medians["auto"],"logits_compared":12*vocab})
    require(data["pass"] == all(c["pass"] for c in result), "overall outcome")
    return {"pass":data["pass"],"cases":result,"timed_generations":sum(60 for c in result if c["pass"])}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: generation_bf16_analysis.py RESULTS.json")
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))), indent=2))
