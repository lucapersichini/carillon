"""Offline validation of shared-cache BF16/F32 catalog evidence."""
import json
import math
from pathlib import Path
import statistics
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def analyze(data):
    require(data["schema"] == "mesh-catalog-bf16-bench-v1", "schema")
    expected = []
    for n, h in ((128, 64), (1024, 512)):
        for slots in (1, 2):
            for r in range(3):
                for method in (("faer", "bf16") if r % 2 == 0 else ("bf16", "faer")):
                    expected.append((n, h, slots*n*h*12, r, method))
    require(len(data["records"]) == len(expected), "record count")
    results = []
    for record, key in zip(data["records"], expected):
        n, h, budget, _, method = key
        require((record["input"], record["hidden"], record["cache_budget_bytes"], record["round"], record["method"]) == key, "record order/identity")
        size = n*h*(6 if method == "bf16" else 12)
        require(record["resident_expert_bytes"] == size, "representation size")
        churn = method == "faer" and budget == n*h*12
        require(len(record["calls"]) == 4, "call count")
        for i, call in enumerate(record["calls"]):
            require(call["request"] == i and math.isfinite(call["wall_ms"]) and call["wall_ms"] > 0, "call order/clock")
            require(math.isfinite(call["max_abs"]) and call["max_abs"] >= 0, "absolute error")
            ratio = call["max_tolerance_ratio"]
            require(math.isfinite(ratio) and ratio >= 0 and call["pass"] == (ratio <= 1), "hidden numerical failure")
            misses = 2*(i+1) if churn else 2
            hits = 0 if churn else 2*i
            evictions = misses-1 if churn else 0
            resident = size if churn else size*2
            require(call["cache"] == {"hits":hits,"misses":misses,"load_attempts":misses,"load_failures":0,
                                     "admission_rejections":0,"evictions":evictions,"resident_bytes":resident,"peak_resident_bytes":resident}, "cache accounting")
            require(resident <= budget, "shared cache budget")
        require(record["cache"] == record["calls"][-1]["cache"], "final cache snapshot")
        require(record["pass"] == all(c["pass"] for c in record["calls"]), "record outcome")
        for name, p in record["profile"].items():
            calls = 8 if name in ("cache_access", "compute") else record["cache"]["load_attempts"]
            require(p["calls"] == calls and p["failures"] == 0 and p["wall_ns"] >= 0, "profile phase counts")
        results.append({"input":n,"hidden":h,"budget":budget,"method":method,"round":record["round"],
                        "first_ms":record["calls"][0]["wall_ms"],"later_ms":[c["wall_ms"] for c in record["calls"][1:]],"pass":record["pass"]})
    require(data["pass"] == all(r["pass"] for r in results), "overall outcome")
    groups = []
    for n, h in ((128, 64), (1024, 512)):
        for slots in (1, 2):
            for method in ("faer", "bf16"):
                rows = [r for r in results if r["input"] == n and r["budget"] == slots*n*h*12 and r["method"] == method]
                groups.append({"input":n,"hidden":h,"f32_slots":slots,"method":method,
                               "first_median_ms":statistics.median(r["first_ms"] for r in rows),
                               "later_median_ms":statistics.median(t for r in rows for t in r["later_ms"])})
    return {"schema":"mesh-catalog-bf16-summary-v1","pass":data["pass"],"records":24,"inferences":96,"expert_invocations":192,"groups":groups}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: catalog_bf16_analysis.py RESULTS.json")
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))), indent=2))
