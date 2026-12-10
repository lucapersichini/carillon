"""Synthetic sequential faer CPU-kernel runner; no checkpoint or network APIs."""
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import time
from cpu_decoder_baseline import windows_memory


MODES = ["reference", "matrix", "faer-experts", "faer-dense", "faer-all"]


def order_for(round_index):
    shift = round_index % 5
    order = MODES[shift:] + MODES[:shift]
    return list(reversed(order)) if (round_index // 5) % 2 else order


def summarize(records, rounds, iterations):
    env = records[0] if records else {}
    if (env.get("schema") != "synthetic-cpu-faer-v1" or env.get("optimized_build") is not True
            or env.get("rounds") != rounds or env.get("iterations") != iterations
            or env.get("kernel_threads") != 1 or env.get("modes") != MODES):
        raise ValueError("matched sequential release experiment required")
    if records[-1] != dict(kind="complete", cases=3, windows=15*rounds, numeric_checks_passed=True):
        raise ValueError("incomplete experiment")
    cases = [r for r in records if r.get("kind") == "case"]
    samples = [r for r in records if r.get("kind") == "sample"]
    if len(cases) != 3 or {c.get("label") for c in cases} != {"small", "medium", "large"} or len(samples) != 15*rounds:
        raise ValueError("case/sample mismatch")
    result = []
    for case in cases:
        errors = case.get("max_abs_error_by_mode", [])
        if len(errors) != 5 or any(not math.isfinite(v) or v < 0 for v in errors):
            raise ValueError("missing numeric checks")
        rows = [r for r in samples if r["label"] == case["label"]]
        indexed = {(r["round"], r["slot"]): r for r in rows}
        if len(rows) != 5*rounds or len(indexed) != 5*rounds:
            raise ValueError("missing/duplicate window")
        for round_index in range(rounds):
            for slot, mode in enumerate(order_for(round_index)):
                row = indexed.get((round_index, slot), {})
                if row.get("mode") != mode or row.get("iterations") != iterations:
                    raise ValueError("rotated order/repetitions mismatch")
                costs = [row["per_request_ms"], *row.get("per_step_ms", [])]
                if len(costs) != 5 or any(not math.isfinite(v) or v <= 0 for v in costs):
                    raise ValueError("invalid request/step cost")
        stats = {}
        for mode in MODES:
            values = [r["per_request_ms"] for r in rows if r["mode"] == mode]
            stats[mode] = dict(windows=len(values), median_ms=statistics.median(values), min_ms=min(values), max_ms=max(values))
        result.append(dict(case=case, latency=stats,
                           reference_over_mode_median_ratios={m: stats["reference"]["median_ms"]/stats[m]["median_ms"] for m in MODES[1:]}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 20 or not 1 <= args.iterations <= 20:
        parser.error("rounds/iterations must be 1..20")
    if args.metadata.stat().st_size > 4096:
        raise ValueError("metadata bound")
    metadata = json.loads(args.metadata.read_text(encoding="utf-8-sig"))
    if (set(metadata) != {"cpu_model", "ram_bytes", "rust_version"}
            or type(metadata["ram_bytes"]) is not int or metadata["ram_bytes"] <= 0
            or not isinstance(metadata["cpu_model"], str) or len(metadata["cpu_model"]) > 256
            or not isinstance(metadata["rust_version"], str) or len(metadata["rust_version"]) > 128):
        raise ValueError("generic hardware metadata required")
    binary = args.binary.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    paths = sorted([*root.glob("crates/mesh-engine/src/**/*.rs"), *root.glob("crates/mesh-model/src/**/*.rs"),
                    *root.glob("crates/mesh-model/examples/support/**/*.rs"), root/"crates/mesh-model/examples/cpu-faer-bench.rs"])
    source = hashlib.sha256()
    for path in paths:
        source.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_text(encoding="utf-8").replace("\r\n", "\n").encode())
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    clock = time.monotonic()
    peak = private = 0
    with (args.output/"raw.jsonl").open("w", encoding="utf-8") as stdout, (args.output/"stderr.txt").open("w", encoding="utf-8") as stderr:
        child = subprocess.Popen([str(binary), str(args.rounds), str(args.iterations)], stdout=stdout, stderr=stderr)
        try:
            while child.poll() is None:
                if time.monotonic() - clock > 300:
                    raise TimeoutError("owned synthetic benchmark exceeded300s")
                if platform.system() == "Windows":
                    ws, commit = windows_memory(child)
                    peak, private = max(peak, ws), max(private, commit)
                time.sleep(.1)
            if child.returncode:
                raise RuntimeError("benchmark failed; preserve raw output and stderr")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()

    records = [json.loads(line) for line in (args.output/"raw.jsonl").read_text().splitlines()]
    summary = dict(schema="synthetic-cpu-faer-report-v1", started_at_utc=started,
                   source_base_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                   source_dirty_at_run=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip()),
                   runtime_source_tree_sha256_lf=source.hexdigest(), binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                   metadata=metadata, os=platform.system(), architecture=platform.machine(),
                   wall_seconds=time.monotonic()-clock, sampled_os_peak_working_set_bytes=peak or None,
                   sampled_private_commit_bytes=private or None, memory_sampling_ms=100, affinity_enforced=False,
                   real_model=False, environment=records[0], cases=summarize(records, args.rounds, args.iterations))
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
