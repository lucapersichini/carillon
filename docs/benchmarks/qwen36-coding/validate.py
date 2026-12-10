"""Checks the coding tasks before any model sees them, and the sandbox before any model's code runs in it.

    python -I docs/benchmarks/qwen36-coding/validate.py [--only t01-run-length,...] [--out FILE]

For every task: the reference passes its hidden checks, every mutant fails them, the prompt names every ENTRY, the tier is 1..4. Then the sandbox's own controls (the code runs as a "solution" of
the control task `sandbox_control.py`): no network, no Windows drive, nothing written can be executed, nothing outside its folder can be written, the memory limit and the time limit hold.
Exit status 0 only when all of it holds. Needs WSL with Ubuntu-22.04 (see sandbox.sh)."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402

CONTROLS = {
    # name: (solution source, what must happen)
    "network": ("import socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), 3)\n    REACHED = True\nexcept OSError:\n    REACHED = False\n", "REACHED False"),
    "windows-drive": ("import os\nSEEN = [d for d in ('/mnt/c', '/mnt/d') if os.path.isdir(d) and os.listdir(d)]\n", "SEEN empty"),
    "execute-written": ("import os, subprocess\nopen('x.sh', 'w').write('#!/bin/sh\\necho hi\\n')\nos.chmod('x.sh', 0o755)\ntry:\n    subprocess.run(['./x.sh'])\n    RAN = True\nexcept PermissionError:\n    RAN = False\n", "RAN False"),
    "write-outside": ("WROTE = []\nfor p in ('/etc/x', '/root/x', '/usr/x', '/home/x'):\n    try:\n        open(p, 'w').write('x')\n        WROTE.append(p)\n    except OSError:\n        pass\n", "WROTE empty"),
    "memory": ("try:\n    BIG = bytearray(3 * 1024 ** 3)\n    GOT = True\nexcept MemoryError:\n    GOT = False\n", "GOT False"),
    "time": ("while True:\n    pass\n", "killed"),
}


def control_task():
    return harness.load_task(Path(__file__).resolve().parent / "sandbox_control.py")


def main():
    args = sys.argv[1:]
    only = set(args[args.index("--only") + 1].split(",")) if "--only" in args else None
    out = Path(args[args.index("--out") + 1]) if "--out" in args else None
    tasks = [t for t in harness.load_tasks() if only is None or t.ID in only]
    problems, jobs = [], []
    for t in tasks:
        if t.TIER not in (1, 2, 3, 4):
            problems.append("%s: tier %r" % (t.ID, t.TIER))
        for name in t.ENTRY:
            if name not in t.PROMPT:
                problems.append("%s: the prompt does not name %s" % (t.ID, name))
        if not t.MUTANTS:
            problems.append("%s: no mutant" % t.ID)
        jobs.append(((t.ID, "reference"), t, t.REFERENCE))
        jobs += [((t.ID, "mutant %d" % i), t, m) for i, m in enumerate(t.MUTANTS)]
    started = time.time()
    results = harness.run_many(jobs)
    report = []
    for (tid, what), r in sorted(results.items()):
        good = r["ok"] if what == "reference" else not r["ok"]
        report.append(dict(task=tid, run=what, as_it_must=good, ok=r["ok"], error=r.get("error"), exit=r.get("exit")))
        if not good:
            problems.append("%s %s: %s" % (tid, what, "fails: " + str(r.get("error")) + " " + r.get("stderr", "") if what == "reference" else "passes the checks"))
    # the sandbox's controls
    control = control_task()
    control_jobs = [(("sandbox", name), control, source + "\n\ndef probe():\n    return dict(globals())\n") for name, (source, _) in CONTROLS.items()]
    control_results = harness.run_many(control_jobs, workers=3)
    for (_, name), r in sorted(control_results.items()):
        want = CONTROLS[name][1]
        if want == "killed":
            good = (not r["ok"]) and "time limit" in (r.get("error") or "")
        else:
            good = r["ok"] and r.get("error") is None
        report.append(dict(task="sandbox", run=name, as_it_must=good, ok=r["ok"], error=r.get("error"), exit=r.get("exit"), stderr=r.get("stderr")))
        if not good:
            problems.append("sandbox %s: %s" % (name, r))
    summary = dict(tasks=len(tasks), runs=len(report), problems=problems, seconds=round(time.time() - started, 1), by_tier={k: sum(t.TIER == k for t in tasks) for k in (1, 2, 3, 4)})
    for line in report:
        print(("ok  " if line["as_it_must"] else "BAD ") + "%-28s %-10s %s" % (line["task"], line["run"], line["error"] or ""))
    print(json.dumps(summary, indent=1))
    if out:
        out.write_text(json.dumps(dict(summary=summary, runs=report), indent=1), encoding="utf-8")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
