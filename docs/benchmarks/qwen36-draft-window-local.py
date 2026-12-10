"""PERF-297: what the draft head costs the reading of a long prompt, with the head reading all of it (`draft_window` 0, as before), with the window the node has by default (2,048 rows) and without the head, on N processes of one PC
with a stand-in checkpoint (8 layers, a head). Run in Linux (WSL) with the static program:
python3 qwen36-draft-window-local.py MODEL_DIR PROGRAM [REPS] [PROMPT_TOKENS]
Each repetition runs the scenarios in another order in one ring of processes. Prints, per scenario, the prompt's time (node 0, ms, to the first token: the head's reading of the last rows is in it because the prompt's last pass is
short) and the median over the repetitions, then each head's cost over reading without it. It checks that every scenario wrote the same tokens: the drafts are verified, so a window changes none."""
import json
import pathlib
import random
import statistics
import subprocess
import sys
import tempfile

model, program = sys.argv[1], sys.argv[2]
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 5
size = int(sys.argv[4]) if len(sys.argv) > 4 else 6200
nodes = 4
random.seed(11)
prompt = [random.randrange(4096) for _ in range(size)]


def ring(scenarios, tmp, tag):
    (tmp / (tag + ".json")).write_text(json.dumps(scenarios))
    procs, logs = [], []
    for me in range(nodes):
        log = open(tmp / ("%s-%d.log" % (tag, me)), "w")
        logs.append(log)
        procs.append(subprocess.Popen([program, "--model", model, "--nodes", str(nodes), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * nodes), "--bind", "127.0.0.1", "--base-port", "47800", "--secret", "cd" * 32,
                                       "--no-placement", "--startup-secs", "120", "--threads", "2", "--no-time-rounds", "--scenarios", str(tmp / (tag + ".json")), "--out", str(tmp / ("%s-%d.out" % (tag, me)))], stdout=log, stderr=subprocess.STDOUT))
    ended = [p.wait(timeout=1800) for p in procs]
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
    return dict(name=name, prompt=prompt, tokens=24, wire="int4", datagram=1436, **extra)


kinds = [("without the head", dict(draft=False)), ("head reads all", dict(draft=True, draft_window=0)), ("head, window 2048", dict(draft=True, draft_window=2048)), ("head, window 512", dict(draft=True, draft_window=512))]
with tempfile.TemporaryDirectory() as t:
    tmp = pathlib.Path(t)
    prefill = {name: [] for name, _ in kinds}
    head = {name: [] for name, _ in kinds}
    tokens = None
    for rep in range(reps):
        order = kinds[rep % len(kinds):] + kinds[:rep % len(kinds)]
        got = ring([one(name, **extra) for name, extra in order], tmp, "run")
        for s in got:
            prefill[s["name"]].append(s["prefill_ms"])
            # what the prompt's time holds besides the passes of the model: the head's reading (and the copies of its rows), timed in the same run, so a slow minute of the PC moves both
            passes = s["prefill_per_pass_ms"]
            head[s["name"]].append(s["prefill_ms"] - passes["total"] * passes["passes"])
            tokens = tokens or s["tokens"]
            assert s["tokens"] == tokens, "other tokens: " + s["name"]
        print("rep", rep, {s["name"]: (round(prefill[s["name"]][-1]), round(head[s["name"]][-1])) for s in got}, "(prompt ms, outside the model's passes ms)", flush=True)
    base = statistics.median(prefill["without the head"])
    for name, _ in kinds:
        med = statistics.median(prefill[name])
        print("%-18s prompt of %d tokens: median %.0f ms (%+.1f%% over without the head); outside the model's passes: median %.0f ms, %.1f%% of the prompt's time" % (name, size, med, (med / base - 1) * 100, statistics.median(head[name]), statistics.median(h / p * 100 for h, p in zip(head[name], prefill[name]))))
    print("same tokens in every scenario and run")
