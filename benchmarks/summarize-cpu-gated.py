"""Validate and summarize the fixed f32 SwiGLU campaign, without model/network I/O."""
import argparse
import json
import math
import re
import statistics
from pathlib import Path


def need(ok, message):
    if not ok:
        raise ValueError(message)


def numbers(raw, keys):
    result = {}
    for key in keys.split():
        v = raw[key]
        need(type(v) in (int, float) and math.isfinite(v) and v >= 0, "invalid finite nonnegative measurement")
        result[key] = v
    return result


def distribution(values):
    values = sorted(values)
    need(bool(values) and values[0] > 0, "positive timing samples required")
    return {"samples": len(values), "min_ms": values[0], "median_ms": statistics.median(values),
            "mean_ms": statistics.mean(values), "p95_ms": values[math.ceil(.95*len(values))-1], "max_ms": values[-1]}


def analyze(raw):
    need(raw["schema"] == "cpu-gated-campaign-v1" and raw["status"] == "passed", "campaign incomplete")
    need(re.fullmatch(r"[0-9a-f]{40}", raw["source_commit"]), "source commit missing")
    rounds, iterations = raw["rounds"], raw["iterations"]
    need(type(rounds) is int and 1 <= rounds <= 20 and type(iterations) is int and 1 <= iterations <= 100, "invalid repetition bounds")
    binaries = []
    for b in raw["binaries"]:
        need(b["name"] in ("cpu-kernel-bench.exe", "compare-generation.exe") and re.fullmatch(r"[0-9A-Fa-f]{64}", b["sha256"]), "invalid artifact")
        binaries.append({"name": b["name"], "sha256": b["sha256"].lower()})
    need(len(binaries) == 2 and len({b["name"] for b in binaries}) == 2, "two artifacts required")
    records = raw["hot"]["records"]
    env, complete = records[0], records[-1]
    need(env["kind"] == "environment" and env["schema"] == "gated-cpu-kernel-v1" and env["precision"] == "f32", "wrong numerical environment")
    need(env["rounds"] == rounds and env["iterations"] == iterations and not env["loading_in_timed_windows"], "timing boundary mismatch")
    features = {}
    for key in ("avx", "avx2", "fma", "avx512f", "amx_tile_cpu_bit", "amx_bf16_cpu_bit", "amx_int8_cpu_bit", "amx_executed", "avx512_executed"):
        need(type(env["features"][key]) is bool, "invalid CPU flag")
        features[key] = env["features"][key]
    need(not features["amx_executed"] and not features["avx512_executed"], "unexpected backend")
    need(env["architecture"] == "x86_64" and env["os"] == "windows", "published campaign targets Windows x86-64")
    cases = [r for r in records if r["kind"] == "case"]
    samples = [r for r in records if r["kind"] == "sample"]
    need(len(cases) == 7 and len({c["label"] for c in cases}) == 7 and len(samples) == 28*rounds and
         len(records) == len(cases)+len(samples)+2 and complete["kind"] == "complete" and complete["all_numeric_checks_passed"] and
         complete["windows"] == len(samples), "hot windows incomplete")
    safe_records = [{"kind":"environment", "schema":env["schema"], "architecture":"x86_64", "os":"windows", "features":features,
                     "precision":"f32", "rounds":rounds, "iterations":iterations, "loading_in_timed_windows":False}]
    summaries = []
    for c in cases:
        label = c["label"]
        need(label in ("synthetic-small", "synthetic-medium", "synthetic-real-shape", "synthetic-large") or
             re.fullmatch(r"pretrained-layer-(0|8|15)-expert-([0-9]|[1-5][0-9]|6[0-3])", label), "unknown case label")
        dims = numbers(c, "input hidden weight_payload_bytes vector_workspace_bytes setup_ms first_reference_ms first_matrix_ms")
        need(dims["weight_payload_bytes"] == 12*dims["input"]*dims["hidden"] and
             dims["vector_workspace_bytes"] == 4*(2*dims["hidden"]+dims["input"]), "payload accounting mismatch")
        correctness = numbers(c["correctness"], "values max_abs_error max_tolerance_ratio absolute_tolerance relative_tolerance")
        need(correctness["values"] == dims["input"] and correctness["max_tolerance_ratio"] <= 1 and correctness["absolute_tolerance"] == 1e-5 and correctness["relative_tolerance"] == 2e-4, "hot numeric check mismatch")
        selected = [s for s in samples if s["label"] == label]
        need(len(selected) == 4*rounds and {(s["round"],s["slot"]) for s in selected} == {(r,i) for r in range(rounds) for i in range(4)}, "unbalanced/missing hot samples")
        safe_records.append({"kind":"case","label":label,**dims,"correctness":correctness})
        for s in selected:
            order = ("reference","matrix","matrix","reference") if s["round"] % 2 == 0 else ("matrix","reference","reference","matrix")
            need(s["kernel"] == order[s["slot"]] and s["iterations"] == iterations and math.isclose(s["per_expert_ms"],s["wall_ms"]/iterations,rel_tol=1e-10), "order/iteration accounting mismatch")
            safe_records.append({"kind":"sample","label":label,"kernel":s["kernel"],**numbers(s,"round slot iterations wall_ms per_expert_ms")})
        variants = {k:distribution([s["per_expert_ms"] for s in selected if s["kernel"] == k]) for k in ("reference","matrix")}
        summaries.append({"label":label,"variants":variants,"observed_matrix_median_change_percent":100*(variants["matrix"]["median_ms"]/variants["reference"]["median_ms"]-1)})
    safe_records.append({"kind":"complete","cases":7,"windows":len(samples),"all_numeric_checks_passed":True})
    need([g["kernel"] for g in raw["generation"]] == ["reference","matrix","matrix","reference"], "full model ABBA missing")
    generation = []
    for i,g in enumerate(raw["generation"]):
        p = g["report"]
        need(g["order"] == i and p["schema"] == "full-generation-check-v1" and p["expert_kernel"] == g["kernel"] and p["generated_ids"] == [510,806,2181] and not p["grouped_provider"] and len(p["runs"]) == 2, "model trace mismatch")
        runs = []
        for position,r in enumerate(p["runs"]):
            need(r["position"] == position and r["next_token_id"] == (806,2181)[position] and r["layer_positions"] == [position+1]*16, "token/KV mismatch")
            check = numbers(r["comparison"], "values max_abs_error absolute_tolerance relative_tolerance original_component_tolerance_violations")
            hidden = numbers(r["hidden_comparison"], "values max_abs_error")
            need(check["values"] == 50304 and check["absolute_tolerance"] == 1e-4 and check["relative_tolerance"] == 2e-4 and hidden["values"] == 2048, "oracle/tolerance mismatch")
            need((r["rejected_wall_ms"] is None) if position == 0 else (type(r["rejected_wall_ms"]) in (int,float) and math.isfinite(r["rejected_wall_ms"]) and r["rejected_wall_ms"] > 0), "rollback evidence missing")
            runs.append({**numbers(r,"position input_token next_token_id decoded_bytes wall_ms head_ms provider_prepare_ms expert_execution_ms"),"rejected_wall_ms":r["rejected_wall_ms"],"comparison":check,"hidden_comparison":hidden,"layer_positions":r["layer_positions"]})
        cache = numbers(p["cache"], "hits misses evictions resident_bytes peak_resident_bytes")
        need(cache["resident_bytes"] <= cache["peak_resident_bytes"] <= 840*1024**2 and cache["hits"]+cache["misses"] == 384, "cache budget/work mismatch")
        generation.append({"order":i,"kernel":g["kernel"],**numbers(g,"process_wall_ms sampled_peak_working_set_bytes"),"report":{"schema":p["schema"],"expert_kernel":g["kernel"],"generated_ids":[510,806,2181],"grouped_provider":False,**numbers(p,"initialization_ms dense_weight_payload_bytes cache_payload_bytes stack_workspace_bytes"),"cache":cache,"runs":runs}})
    full = {k:distribution([g["process_wall_ms"] for g in generation if g["kernel"] == k]) for k in ("reference","matrix")}
    campaign = {"schema":raw["schema"],"status":"passed","source_commit":raw["source_commit"],"rounds":rounds,"iterations":iterations,"binaries":binaries,
                "hot":{"records":safe_records,**numbers(raw["hot"],"process_wall_ms sampled_peak_working_set_bytes")},"generation":generation}
    return {"schema":"cpu-gated-evidence-v1","campaign":campaign,"hot_summaries":summaries,"generation_process_walls":full,
            "observed_full_matrix_mean_change_percent":100*(full["matrix"]["mean_ms"]/full["reference"]["mean_ms"]-1),
            "accepted_predictions":8,"deliberate_rollback_checks":4,"matrixmultiply_version":"0.3.10","runtime_dispatch_attribution":"source-based FMA+AVX2 when available; no instruction trace",
            "quantization":"none; f32 execution","default_changed":False,"physical_lan":False,"vm_or_cloud_created":False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = analyze(json.loads(Path(args.input).read_text(encoding="utf-8-sig")))
    Path(args.output).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


if __name__ == "__main__":
    main()
