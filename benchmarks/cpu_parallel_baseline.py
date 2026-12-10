"""Synthetic local expert-parallelism runner; no checkpoint or network APIs."""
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


def order_for(round_index):
    order = [0, 1, 2, 4]
    shift = round_index % 4
    order = order[shift:] + order[:shift]
    return list(reversed(order)) if (round_index // 4) % 2 else order


def summarize(records, rounds, iterations):
    environment = records[0] if records else {}
    if (environment.get("schema") != "synthetic-cpu-parallel-v1"
            or environment.get("optimized_build") is not True
            or environment.get("rounds") != rounds
            or environment.get("iterations") != iterations
            or environment.get("kernel") != "reference"):
        raise ValueError("matched release reference experiment required")
    if records[-1] != dict(kind="complete", cases=6, windows=24*rounds, exact_checks_passed=True):
        raise ValueError("incomplete experiment")
    cases = [row for row in records if row.get("kind") == "case"]
    samples = [row for row in records if row.get("kind") == "sample"]
    identities = {(label, top_k) for label in ["small", "medium", "large"] for top_k in [2, 4]}
    if len(cases) != 6 or {(c.get("label"), c.get("top_k")) for c in cases} != identities or len(samples) != 24*rounds:
        raise ValueError("case/sample count mismatch")
    result = []
    for case in cases:
        if case.get("max_abs_error") != 0:
            raise ValueError("arithmetic changed")
        rows = [row for row in samples if (row["label"], row["top_k"]) == (case["label"], case["top_k"])]
        indexed = {(row["round"], row["slot"]): row for row in rows}
        if len(rows) != 4*rounds or len(indexed) != 4*rounds:
            raise ValueError("missing/duplicate window")
        for round_index in range(rounds):
            for slot, workers in enumerate(order_for(round_index)):
                row = indexed.get((round_index, slot), {})
                if row.get("workers") != workers or row.get("iterations") != iterations:
                    raise ValueError("rotated order/repetitions mismatch")
                values = [row["per_request_ms"], *row.get("per_step_ms", [])]
                if len(values) != 5 or any(not math.isfinite(v) or v <= 0 for v in values):
                    raise ValueError("invalid request/step latency")
        modes = {}
        for workers in [0, 1, 2, 4]:
            values = [row["per_request_ms"] for row in rows if row["workers"] == workers]
            modes[str(workers)] = dict(windows=len(values), median_ms=statistics.median(values), min_ms=min(values), max_ms=max(values))
        result.append(dict(case=case, latency=modes,
                           serial_over_pool_median_ratios={str(w): modes["0"]["median_ms"]/modes[str(w)]["median_ms"] for w in [1, 2, 4]}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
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
                    *root.glob("crates/mesh-model/examples/support/**/*.rs"), root/"crates/mesh-model/examples/cpu-parallel-bench.rs"])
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
    summary = dict(schema="synthetic-cpu-parallel-report-v1", started_at_utc=started,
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
