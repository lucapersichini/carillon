"""Offline validation of authored BF16 adapter diagnostics; no weights/cloud."""
import json
import math
from pathlib import Path
import statistics
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_metric(metric):
    for k in ("max_abs", "max_tolerance_ratio"):
        require(math.isfinite(metric[k]) and metric[k] >= 0, "invalid numerical metric")
    require(metric["pass"] == (metric["max_tolerance_ratio"] <= 1), "hidden numerical failure")


def analyze(data):
    require(data["schema"] == "mesh-bf16-adapter-diagnostic-v1", "schema")
    require(not data["smoke"] and data["rounds"] == 5 and data["iterations"] == 4, "full configuration required")
    expected = {(n, h, seed, o) for n, h in ((128, 64), (512, 256), (2048, 1024))
                for seed in (42, 59, 76, 93) for o in (False, True)}
    require(len(data["cases"]) == 24, "case count")
    seen = set()
    records = []
    bits = 0
    for c in data["cases"]:
        n, h = c["input"], c["hidden"]
        key = (n, h, c["seed"], c["outliers"])
        require(key in expected and key not in seen, "case identity")
        seen.add(key)
        require(c["bf16_payload_bytes"] == 6*n*h and c["f32_payload_bytes"] == 12*n*h, "weight payload")
        require(c["workspace_bytes"] == (2*h+n)*4, "workspace budget")
        require(len(c["accuracy"]) == 4 and [a["input"] for a in c["accuracy"]] == list(range(4)), "input coverage")
        for a in c["accuracy"]:
            for k in ("auto_vs_f64", "portable_vs_f64", "faer_vs_f64", "serial_vs_f64", "auto_vs_serial"):
                check_metric(a[k])
            require(isinstance(a["auto_portable_bits_equal"], bool), "bit comparison")
            bits += a["auto_portable_bits_equal"]
            require([s["stage"] for s in a["stages"]] == ["gate", "up", "down_shared_serial_hidden"], "stage scope")
            for s in a["stages"]:
                check_metric(s["serial_vs_f64"])
                check_metric(s["adapter_vs_f64"])
        contract = all(a["auto_vs_f64"]["pass"] and a["portable_vs_f64"]["pass"] and a["auto_portable_bits_equal"] for a in c["accuracy"])
        legacy = all(a["auto_vs_serial"]["pass"] for a in c["accuracy"])
        require(c["adapter_contract_passed"] == contract and c["legacy_parity_passed"] == legacy, "case outcome")
        require(len(c["windows"]) == 20, "window count")
        times = {"adapter": [], "faer": []}
        for r in range(5):
            order = ("adapter", "faer", "faer", "adapter") if r % 2 == 0 else ("faer", "adapter", "adapter", "faer")
            for slot, method in enumerate(order):
                w = c["windows"][r*4+slot]
                require((w["round"], w["slot"], w["method"], w["iterations"]) == (r, slot, method, 4), "pairing")
                require(math.isfinite(w["per_call_ms"]) and w["per_call_ms"] > 0, "clock")
                times[method].append(w["per_call_ms"])
        medians = {m: statistics.median(v) for m, v in times.items()}
        records.append({"input":n, "hidden":h, "seed":c["seed"], "outliers":c["outliers"],
                        "adapter_contract_passed":contract, "legacy_parity_passed":legacy,
                        "medians_ms":medians, "faer_over_adapter":medians["faer"]/medians["adapter"]})
    require(seen == expected, "missing case")
    require(data["adapter_contract_passed"] == all(c["adapter_contract_passed"] for c in records), "overall contract")
    require(data["legacy_parity_passed"] == all(c["legacy_parity_passed"] for c in records), "overall parity")
    return {"schema":"mesh-bf16-adapter-summary-v1", "adapter_contract_passed":data["adapter_contract_passed"],
            "legacy_parity_passed":data["legacy_parity_passed"], "auto_portable_bits_equal":bits,
            "strictly_admitted_cases":sum(c["adapter_contract_passed"] and c["legacy_parity_passed"] for c in records),
            "timed_calls":1920, "windows":480, "cases":records}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: bf16_adapter_analysis.py RESULTS.json")
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))), indent=2))
