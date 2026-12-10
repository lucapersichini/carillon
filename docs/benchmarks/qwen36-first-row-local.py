"""PERF-296: the first row of a round against the others, per layer call (microseconds, p50 of the mixers' calls), a round of 1 and of 2 drafts that are all right, on N processes of one PC with a stand-in checkpoint.
Two programs, alternating, REPS times each: python3 qwen36-first-row-local.py MODEL_DIR PROGRAM_A PROGRAM_B [REPS]. Run in Linux (WSL) with the static programs. Prints, per program, the median over the runs of the
first part's call time minus the mean of the other parts' (the scenarios `time_parts`), and checks that every run wrote the same tokens."""
import json
import pathlib
import random
import subprocess
import sys
import tempfile

model, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
nodes = 4
random.seed(7)
prompt = [random.randrange(4096) for _ in range(60)]


def ring(program, scenarios, tmp, tag):
    (tmp / (tag + ".json")).write_text(json.dumps(scenarios))
    procs, logs = [], []
    for me in range(nodes):
        log = open(tmp / ("%s-%d.log" % (tag, me)), "w")
        logs.append(log)
        procs.append(subprocess.Popen([program, "--model", model, "--nodes", str(nodes), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * nodes), "--bind", "127.0.0.1", "--base-port", "47700", "--secret", "ab" * 32,
                                       "--no-placement", "--startup-secs", "120", "--threads", "2", "--no-time-rounds", "--scenarios", str(tmp / (tag + ".json")), "--out", str(tmp / ("%s-%d.out" % (tag, me)))], stdout=log, stderr=subprocess.STDOUT))
    ended = [p.wait(timeout=900) for p in procs]
    for log in logs:
        log.close()
    if any(ended):
        print((tmp / (tag + "-0.log")).read_text()[-1500:])
        sys.exit(1)
    results = [json.loads((tmp / ("%s-%d.out" % (tag, me))).read_text())["scenarios"] for me in range(nodes)]
    for i in range(len(scenarios)):
        assert all(r[i]["tokens"] == results[0][i]["tokens"] for r in results), "the nodes disagree"
    return results[0]


def one(name, **extra):
    return dict(name=name, prompt=prompt, tokens=48, wire="int4", datagram=1436, **extra)


with tempfile.TemporaryDirectory() as t:
    tmp = pathlib.Path(t)
    tokens = ring(old, [one("plain", draft=False)], tmp, "first")[0]["tokens"]
    wrong = [(x + 1) % 4096 for x in tokens]
    import statistics
    pen = {"pool": {"rows1": [], "rows2": []}, "shared": {"rows1": [], "rows2": []}}
    first = None
    for rep in range(int(sys.argv[4]) if len(sys.argv) > 4 else 5):
        for label, program in (("pool", old), ("shared", new)) if rep % 2 == 0 else (("shared", new), ("pool", old)):
            scenarios = [one("rows1", drafts_from=tokens, drafts=1, round_parts=8, overlap=False, time_parts=True), one("rows2", drafts_from=tokens, drafts=2, round_parts=8, overlap=False, time_parts=True)]
            got = ring(program, scenarios, tmp, "run")
            for s in got:
                times = {(p["part"], p["experts"]): p["p50_us"] for p in (s["part_times"] or []) if not p["experts"]}
                p0 = times[(0, False)]
                rest = [v for (part, e), v in times.items() if part not in (None, 0)]
                pen[label][s["name"]].append(p0 - statistics.mean(rest))
            if first is None:
                first = [s["tokens"] for s in got]
            assert [s["tokens"] for s in got] == first, "other tokens"
        print("rep", rep, {k: {n: [round(x) for x in v] for n, v in d.items()} for k, d in pen.items()}, flush=True)
    for label in pen:
        print(label, "first row minus the others, us per layer call, median:", {n: round(statistics.median(v)) for n, v in pen[label].items()})
    print("same tokens in every run")
