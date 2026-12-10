"""Local file fault probes for a built compare-sparse-block executable."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory; existing artifacts preserved")
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/compare-sparse-block.exe"))
    args = parser.parse_args()
    source = args.oracle_directory.resolve()
    output = args.output.resolve()
    binary = args.binary.resolve()
    if not binary.is_file():
        raise ValueError("build the comparison example first")
    with (source / "oracle.json").open("rb") as stream:
        oracle_bytes = stream.read(1024 * 1024 + 1)
    if len(oracle_bytes) > 1024 * 1024:
        raise ValueError("oracle JSON too large")
    oracle = json.loads(oracle_bytes)
    selected = sorted(int(r["expert"]) for r in oracle["samples"][0]["routes"])
    if len(selected) < 2 or len(set(selected)) != len(selected):
        raise ValueError("need at least two distinct selected experts")
    first_file = f"expert-{selected[0]}.safetensors"
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for kind in ("missing-selected-expert", "corrupted-selected-expert"):
        case = output / kind
        case.mkdir()
        for filename in ("oracle.json", "router.safetensors", first_file):
            shutil.copyfile(source / filename, case / filename)
        if kind.startswith("corrupted"):
            with (case / first_file).open("r+b") as stream:
                stream.seek(-1, 2)
                value = stream.read(1)
                stream.seek(-1, 2)
                stream.write(bytes([value[0] ^ 1]))
        start = time.perf_counter()
        result = subprocess.run([str(binary), str(case)], capture_output=True, text=True, timeout=10)
        elapsed = time.perf_counter() - start
        (case / "stdout.txt").write_text(result.stdout)
        (case / "stderr.txt").write_text(result.stderr)
        if result.returncode == 0 or result.stdout.strip():
            raise ValueError("fault unexpectedly returned successful/partial output")
        expected = "SHA256 mismatch" if kind.startswith("corrupted") else "NotFound"
        if expected not in result.stderr:
            raise ValueError(f"unexpected failure: {result.stderr}")
        records.append(dict(case=kind, exit_code=result.returncode, seconds=elapsed,
                            stdout_bytes=len(result.stdout.encode()), stderr=result.stderr.strip(), watchdog_used=False))
        (output / "fault-results.json").write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
