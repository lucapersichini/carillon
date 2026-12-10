"""Validate authored evidence without weights, cloud access or third-party packages."""
import json
import math
from pathlib import Path
import statistics
import sys

METHODS = ("faer", "dense-f32-control", "bf16-inline", "exponent-packed", "column-products", "shared-pairs")
KINDS = ("alphabet-4", "broad-bf16", "shared-pairs", "unique-column")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def analyze(data):
    require(data["schema"] == "mesh-authored-lossless-reuse-v1", "schema")
    require(data["seed"] == 42 and data["rounds"] == 5 and data["iterations"] == 4, "configuration")
    require(not data["smoke"], "full evidence required")
    require(data["logical_payload_limit"] == 512*1024*1024, "declared logical budget")
    require(finite(data["wall_seconds"]) and data["wall_seconds"] > 0, "wall clock")
    expected = {(n, h, k, 1) for n, h in ((128, 64), (512, 256), (2048, 1024)) for k in KINDS}
    expected |= {(2048, 1024, k, 4) for k in ("broad-bf16", "shared-pairs")}
    require(len(data["cases"]) == len(expected), "case count")
    found = set()
    results = []
    failed_checks = 0
    total_checks = 0
    exact_checks = 0
    for case in data["cases"]:
        n, h, kind, bank = case["input"], case["hidden"], case["kind"], case["bank"]
        key = (n, h, kind, bank)
        require(key in expected and key not in found, "case identity")
        found.add(key)
        require(case["coefficients"] == 3*n*h, "coefficient count")
        require(0 < case["co_resident_logical_bytes"] <= data["logical_payload_limit"], "logical budget")
        checks = case["accuracy"]
        require(len(checks) == bank*4*len(METHODS), "accuracy coverage")
        identities = set()
        for check in checks:
            identity = (check["model"], check["input"], check["method"])
            require(identity[0] in range(bank) and identity[1] in range(4) and identity[2] in METHODS, "accuracy identity")
            require(identity not in identities, "duplicate accuracy")
            identities.add(identity)
            ratios = [check[k] for k in ("max_tolerance_ratio", "faer_max_tolerance_ratio", "f64_max_tolerance_ratio")]
            require(all(finite(v) and v >= 0 for v in ratios), "accuracy ratios")
            for k in ("max_abs", "faer_max_abs", "f64_max_abs"):
                require(finite(check[k]) and check[k] >= 0, "accuracy error")
            exact = check.get("storage_matches_dense_control_bits", check.get("packed_matches_dense_control_bits"))
            if exact is not None:
                require(isinstance(exact, bool), "storage parity")
                exact_checks += 1
            passed = all(r <= 1 for r in ratios) and exact is not False
            require(check["pass"] == passed, "numerical failure was hidden")
            failed_checks += not passed
        require(case["accuracy_passed"] == all(c["pass"] for c in checks), "case admission")
        total_checks += len(checks)
        windows = case["windows"]
        require(len(windows) == 60, "window count")
        times = {m: [] for m in METHODS}
        for round_index in range(5):
            order = list(METHODS[round_index:]+METHODS[:round_index])
            order += order[::-1]
            for slot, method in enumerate(order):
                w = windows[round_index*12+slot]
                require((w["round"], w["slot"], w["method"], w["iterations"]) == (round_index, slot, method, 4), "window order/count")
                require(finite(w["per_call_ms"]) and w["per_call_ms"] > 0, "clock")
                times[method].append(w["per_call_ms"])
        require([s["method"] for s in case["summary"]] == list(METHODS), "summary coverage")
        by_method = {}
        for summary in case["summary"]:
            method = summary["method"]
            require(math.isclose(summary["median_ms"], statistics.median(times[method]), rel_tol=1e-12), "median")
            require(summary["payload_bytes_per_expert"] > 0, "payload")
            by_method[method] = dict(summary)
        require(by_method["faer"]["payload_bytes_per_expert"] == n*h*12, "dense payload")
        require(by_method["dense-f32-control"]["payload_bytes_per_expert"] == n*h*12, "control payload")
        require(by_method["bf16-inline"]["payload_bytes_per_expert"] == n*h*6, "BF16 payload")
        packed = 3*n*h*3//2 + 45 + 4*(2*h+n+3) + 3*case["escape_weights"]
        require(by_method["exponent-packed"]["payload_bytes_per_expert"] == packed, "packed payload")
        for summary in by_method.values():
            summary["faer_over_method"] = by_method["faer"]["median_ms"]/summary["median_ms"]
            summary["bf16_over_method"] = by_method["bf16-inline"]["median_ms"]/summary["median_ms"]
        results.append({"input":n, "hidden":h, "kind":kind, "bank":bank,
                        "eligible":case["accuracy_passed"], "methods":by_method})
    require(found == expected, "case coverage")
    require(data["accuracy_passed"] == all(r["eligible"] for r in results), "overall admission")
    return {"schema":"mesh-authored-lossless-summary-v1", "all_accuracy_passed":data["accuracy_passed"],
            "cases":results, "failed_checks":failed_checks, "numerical_checks":total_checks,
            "storage_bit_checks":exact_checks, "windows":len(results)*60, "timed_calls":len(results)*60*4}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: lossless_reuse_analysis.py RESULTS.json")
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))), indent=2))
