"""PERF-352 and PERF-353: THE SUPERVISOR TRIED ON ONE PC. Several supervisors over loopback, each with a folder of its own as if it were a PC: the first holds the 16 node files of a random stand-in (`qwen36-standin.py`) and is
the one people ask from, the others begin with nothing. Then PCs are "lost" (their supervisor is killed) and come back. At every step the ring that stands answers the same request, and its tokens are compared with
those of a ring of the same size started by hand over the same files. The times include copying files and writing the stand-in's shares into memory on one PC: they say NOTHING of the real model or of a network.

    python qwen36-standin.py STANDIN_DIR
    cargo build --release -p mesh-model --example qwen36-ring-bundle
    cargo build --release -p mesh-peer --features real-model --example qwen-ring-node --example qwen-ring-supervisor
    python qwen36-supervisor-local.py NODE_PROGRAM SUPERVISOR_PROGRAM BUNDLE_PROGRAM STANDIN_DIR [--pcs 8] [--work FOLDER] [--secret] [--slow MB] [--timing key=seconds,...]

`--slow MB`: only one loss, that of both PCs of a pair, after every supervisor is started again with `--copy-limit MB`, so that the copy that makes a ring takes minutes: a request asked at once must be answered all
the same. `--timing`: another set of waits than the trial's own (for a supervisor of an earlier build, which does not know them all).
`--secret`: the supervisors and their nodes are given a secret file made for the trial (still on loopback only, nothing broadcast); without it they use the one for rings on a single PC.
Where people ask takes the PC's key first (roadmap R1): the trial makes one in its folder (`--local-key-file`) and every connection of it begins with that login line, as the interface's does.

`--report PATH` (default `qwen36-supervisor-local-results.json` in the working directory): a machine-readable report of the run, anonymized as `metadata-privacy.md` asks — the steps with their measured times and
whether the tokens matched the ring started by hand, the anonymized context, and the outcome. When a step was wrong or a phase did not finish within its deadline the report says which one, and the exit code
is nonzero; a run where everything was as it should be exits zero.
"""

import importlib.util
import json
import os
import pathlib
import platform
import random
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time


def option(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


NODE, SUPERVISOR, BUNDLE, STANDIN = (str(pathlib.Path(a).resolve()) for a in sys.argv[1:5])
PCS = int(option("--pcs", 8))
SLOW = option("--slow", None)
TIMING = "settle=2,adopt=60,idle=5,steady=20,roster=3,away=15,rescue=5,stuck=30"
PORT, DOOR, NODES_PORT, TOKENS, LIMIT = 47600, 47790, 33000, 48, 420
NODE_NAME = "qwen-ring-node-supervisor-trial.exe" if os.name == "nt" else "ring-node-trial"
STARTED = time.time()
REPORT_PATH = option("--report", "qwen36-supervisor-local-results.json")
# the anonymized context of the run: no hostnames, account names or paths, as metadata-privacy.md asks
CONTEXT = {"os": platform.system().lower(), "pcs": PCS, "slow_mb_s": int(SLOW) if SLOW else None, "secret": "--secret" in sys.argv, "timing": option("--timing", TIMING), "seed": 5}
STEPS = []


def note(entry):
    """One fact of the run for the machine-readable report, stamped with the harness's clock."""
    entry["at_s"] = round(time.time() - STARTED, 1)
    STEPS.append(entry)


def write_report(failure, wrong):
    """The machine-readable report of the run: the anonymized context, the outcome, what was wrong if anything was, and every step with the times it measured."""
    report = {
        "harness": "qwen36-supervisor-local",
        "scope": "loopback only: the logic of loss and rejoin; nothing of the real model or of a network",
        "context": CONTEXT,
        "outcome": "failed" if failure or wrong else "passed",
        "wrong": list(wrong),
        "steps": STEPS,
    }
    if failure:
        report["failure"] = failure.splitlines()[0]
    pathlib.Path(REPORT_PATH).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

saved = sys.argv
sys.argv = ["", NODE, BUNDLE, STANDIN]
spec = importlib.util.spec_from_file_location("files_harness", pathlib.Path(__file__).with_name("qwen36-node-files-local.py"))
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)
sys.argv = saved


def say(what):
    print(f"[{time.time() - STARTED:7.1f} s] {what}", flush=True)


def node_processes():
    if os.name == "nt":
        listed = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {NODE_NAME}", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
        return sum(NODE_NAME.lower() in line.lower() for line in listed.splitlines())
    return len(subprocess.run(["pgrep", "-f", NODE_NAME], capture_output=True, text=True).stdout.split())


class Office:
    def __init__(self, work):
        self.work, self.running, self.extra = work, {}, []
        self.supervisor = shutil.copy(SUPERVISOR, work / ("supervisor-trial" + pathlib.Path(SUPERVISOR).suffix))
        self.node = shutil.copy(NODE, work / NODE_NAME)
        self.sealed = []
        # the PC's key of this trial, in its own folder: the door takes no line before it
        self.key_file = work / "local-key"
        self.key = secrets.token_hex(32)
        self.key_file.write_text(self.key)
        if "--secret" in sys.argv:
            file = work / "secret.txt"
            file.write_text(secrets.token_hex(32))
            self.sealed = ["--secret-file", str(file), "--bind", "127.0.0.1", "--no-broadcast"]

    def folder(self, k):
        return self.work / f"pc-{k}"

    def start(self, k):
        command = [self.supervisor, "--files", str(self.folder(k)), "--port", str(PORT + k), "--name", f"pc-{k}", "--node", self.node, "--base-port", str(NODES_PORT), "--timing", option("--timing", TIMING), *self.extra]
        command += ["--local-key-file", str(self.key_file)]
        command += self.sealed
        if k:
            command += ["--peer", f"127.0.0.1:{PORT}"]
        else:
            command += ["--converse", f"127.0.0.1:{DOOR}"]
        command += ["--", "--no-placement", "--busy-poll", "0", "--wire", "int4"]
        log = open(self.work / f"pc-{k}.log", "a")
        self.running[k] = (subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log)

    def lose(self, k):
        process, log = self.running.pop(k)
        process.kill()
        process.wait()
        log.close()

    def stop(self):
        for k in list(self.running):
            self.lose(k)

    def said(self, k, word):
        return [line for line in (self.work / f"pc-{k}.log").read_text(errors="replace").splitlines() if word in line]

    def login(self):
        """The line every connection to where people ask begins with."""
        return (json.dumps({"key": self.key}) + "\n").encode()

    def status(self):
        with socket.create_connection(("127.0.0.1", DOOR), timeout=10) as link:
            link.sendall(self.login() + b'{"supervisor":"status"}\n')
            return json.loads(link.makefile("r", encoding="utf-8").readline())

    def wait(self, what, good, limit=LIMIT):
        began, last = time.time(), None
        while time.time() - began < limit:
            try:
                last = self.status()
                if last and good(last):
                    say(f"{what}: after {time.time() - began:.1f} s")
                    note({"kind": "wait", "what": what, "seconds": round(time.time() - began, 1), "limit_s": limit})
                    return last
            except (OSError, ValueError):
                pass
            time.sleep(0.5)
        tails = "\n".join(f"--- pc-{k}\n" + "\n".join((self.work / f"pc-{k}.log").read_text(errors="replace").splitlines()[-12:]) for k in range(PCS))
        raise SystemExit(f"{what}: not within {limit} s\n{json.dumps(last, indent=1)}\n{tails}")

    def ring(self, nodes, without=()):
        def good(s):
            heard = {pc["name"] for pc in s["pcs"] if pc["heard"]}
            return s["ring"]["state"] == "complete" and s["ring"]["nodes"] == nodes and not heard & {f"pc-{k}" for k in without}
        return self.wait(f"a ring of {nodes} stands" + (f" without {', '.join(f'pc-{k}' for k in without)}" if without else ""), good)

    def ask(self, prompt, most=TOKENS, after=None):
        """The tokens written after `prompt` and what ended them (None: all were written). `after`: a count of tokens, and what to do once they have come."""
        with socket.create_connection(("127.0.0.1", DOOR), timeout=LIMIT) as link:
            lines = link.makefile("r", encoding="utf-8")
            link.sendall(self.login() + (json.dumps({"reset": True}) + "\n").encode())
            first = json.loads(lines.readline() or "null")
            if not first or "ok" not in first:
                return [], f"to the reset: {first}"
            link.sendall((json.dumps({"append": prompt, "max_new": most}) + "\n").encode())
            tokens = []
            while True:
                got = json.loads(lines.readline() or "null")
                if got is None or "error" in got:
                    return tokens, got["error"] if got else "the connection ended without a word"
                if "done" in got:
                    return tokens, None
                tokens.append(got["token"])
                if after and len(tokens) == after[0]:
                    after[1]()


def main():
    random.seed(5)
    vocabulary = json.loads((pathlib.Path(STANDIN) / "config.json").read_text())["vocab_size"]
    prompt = [random.randrange(100, vocabulary) for _ in range(200)]
    where = option("--work", None)
    with tempfile.TemporaryDirectory(dir=where, ignore_cleanup_errors=True) as folder:
        work = pathlib.Path(folder)
        seed = work / "pc-0"
        say(f"files of 16 nodes: {harness.write_files(seed, 16) / 1e9:.2f} GB, in the folder of pc-0")
        full = max(size for size in (2, 4, 8, 16) if size <= PCS)
        # a ring of another size rounds its sums otherwise, and on a random stand-in that soon shows: each size has its own reference
        reference = {}
        for k, size in enumerate((full, full // 2)):
            reference[size] = harness.answers(work, seed, size, 35000 + 2000 * k, prompt)[0]
            say(f"a ring of {size} started by hand writes {len(reference[size])} tokens, first {reference[size][:6]}")
        office = Office(work)
        wrong = []

        def stats_of(status):
            """What the nodes of the ring say of themselves (roadmap R4.2), by PC: the PCs in the ring, and whether the others say nothing."""
            return {pc["name"]: pc.get("stats") for pc in status["pcs"] if pc["place"] is not None}, [pc["name"] for pc in status["pcs"] if pc["place"] is None and pc.get("stats")]

        def check_stats(step, before):
            """Every PC in the ring says its memory and its links, and its numbers have grown since the request was asked (of the same ring: another one counts from nothing); a PC out of the ring says none."""
            number, earlier = before

            def said(status):
                now, outside = stats_of(status)
                floor = (lambda name: earlier.get(name, {}).get("links_sent", -1)) if status["ring"]["number"] == number else (lambda name: -1)
                return bool(now) and not outside and all(s and s["memory_mb"] > 0 and s["links_sent"] > floor(name) for name, s in now.items())
            try:
                status = office.wait(f"{step}: every node of the ring says its status", said, limit=40)
            except SystemExit as why:
                say(f"  {step}: STATUS NOT SAID: {str(why).splitlines()[0]}")
                wrong.append(f"{step}: status")
                return
            now, _ = stats_of(status)
            # (a message may be sent again more than once, so the resends may pass the messages)
            bad = [name for name, s in now.items() if s["drafts_taken"] > s["drafts"]]
            if bad:
                say(f"  {step}: NONSENSE in the status of {bad}: {[now[n] for n in bad]}")
                wrong.append(f"{step}: status numbers")
            first = min(now)
            say(f"  {step}: status of {first}: {now[first]}; memory of the ring's PCs {sorted(s['memory_mb'] for s in now.values())} MB")

        def check(step):
            asked_of = office.status()
            before = (asked_of["ring"]["number"], {name: s for name, s in stats_of(asked_of)[0].items() if s})
            tokens, error = office.ask(prompt)
            if error:
                raise SystemExit(f"{step}: after {len(tokens)} tokens: {error}")
            alive = node_processes()
            nodes = office.status()["ring"]["nodes"]
            say(f"  {step}: {len(tokens)} tokens, {'the same as' if tokens == reference.get(nodes) else 'DIFFERENT from'} the ring of {nodes} started by hand; node processes on this PC: {alive}")
            note({"kind": "check", "step": step, "ring_nodes": nodes, "tokens": len(tokens), "matches_reference": tokens == reference.get(nodes), "node_processes": alive, "passed": tokens == reference.get(nodes) and alive == nodes})
            if tokens != reference.get(nodes) or alive != nodes:
                wrong.append(step)
            check_stats(step, before)

        def verdict():
            say("every ring wrote what a ring of its size started by hand writes" if not wrong else f"WRONG at: {wrong}")

        def copies():
            return sum(len(office.said(k, ' copied node-')) for k in range(PCS))

        def pair_lost():
            """Both PCs of a pair are lost and the ring is asked at once, again and again until it answers."""
            held = {pc["name"]: pc["files"] for pc in office.status()["pcs"]}
            lost, twin = next((a, b) for a in range(1, PCS) for b in range(a + 1, PCS) if held[f"pc-{a}"] == held[f"pc-{b}"])
            before = copies()
            office.lose(lost)
            office.lose(twin)
            when, refused = time.time(), 0
            say(f"pc-{lost} and pc-{twin}, which hold the same files ({held[f'pc-{lost}']}), are lost; the ring is asked at once")
            while True:
                tokens, error = office.ask(prompt)
                if not error:
                    break
                say(f"  told {time.time() - when:.1f} s after the loss: {error}")
                refused += "there is no ring to ask" in error
                if time.time() - when > LIMIT:
                    raise SystemExit("not answered")
                time.sleep(1)
            nodes = office.status()["ring"]["nodes"]
            answered_in = time.time() - when
            say(f"  answered {answered_in:.1f} s after the loss by a ring of {nodes}, {'the same tokens as' if tokens == reference.get(nodes) else 'DIFFERENT tokens from'} one started by hand; times told there was no ring: {refused}; files copied by then: {copies() - before}")
            note({"kind": "event", "what": "a request asked at once after a pair was lost", "seconds_after_loss": round(answered_in, 1), "ring_nodes": nodes, "matches_reference": tokens == reference.get(nodes), "times_told_no_ring": refused, "files_copied": copies() - before, "passed": tokens == reference.get(nodes) and not refused})
            if tokens != reference.get(nodes) or refused:
                wanted = "a request asked at once after a pair was lost"
                wrong.append(wanted)
            return lost, twin, before

        failure = None
        try:
            for k in range(PCS):
                office.folder(k).mkdir(exist_ok=True)
                office.start(k)
            say(f"{PCS} supervisors started; only pc-0 holds files")
            standing = office.ring(full)
            held = {pc["name"]: pc["files"] for pc in standing["pcs"]}
            say("  files held: " + "; ".join(f"{name} {files if len(files) < 16 else 'all 16'}" for name, files in sorted(held.items(), key=lambda p: int(p[0].split('-')[1]))))
            say(f"  files copied: {copies()}")
            check("first ring")

            if SLOW:
                office.stop()
                time.sleep(3)
                office.extra = ["--copy-limit", SLOW]
                for k in range(PCS):
                    office.start(k)
                say(f"every supervisor started again, a copy to a PC taking {SLOW} MB a second at most")
                office.ring(full)
                check("the ring again, from the files held")
                lost, twin, before = pair_lost()
                office.ring(full // 2, without=[lost, twin])
                verdict()
            else:
                lost, when = 3, []

                def lose():
                    office.lose(lost)
                    when.append(time.time())
                    say(f"pc-{lost} is lost (its supervisor killed) while the ring writes")

                tokens, error = office.ask(prompt, most=4000, after=(5, lose))
                told_in = time.time() - when[0]
                say(f"  the program that was asking was told after {told_in:.1f} s, with {len(tokens)} tokens: {error}")
                note({"kind": "event", "what": "the program asking was told the ring ended", "seconds_after_loss": round(told_in, 1), "tokens_written": len(tokens), "passed": bool(error) and "the ring ended" in error})
                if not error or "the ring ended" not in error:
                    wrong.append("a ring lost while it wrote was not said")
                check("asked again at once")
                answered_in = time.time() - when[0]
                say(f"  the next request was answered {answered_in:.1f} s after the loss")
                note({"kind": "event", "what": "the next request answered after the loss", "seconds_after_loss": round(answered_in, 1)})
                office.ring(full // 2, without=[lost])
                logs = sorted(office.folder(lost).glob("supervisor/node-*.log"), key=lambda p: p.stat().st_mtime)
                say(f"  the last line of pc-{lost}'s own node: {logs[-1].read_text(errors='replace').strip().splitlines()[-1]}")
                check(f"without pc-{lost}")
                say(f"  files copied since the start: {copies()}")

                idle = socket.create_connection(("127.0.0.1", DOOR), timeout=LIMIT)
                answered = idle.makefile("r", encoding="utf-8")
                idle.sendall(office.login() + (json.dumps({"reset": True}) + "\n").encode())
                say(f"  a connection asks the ring of {full // 2} and is kept open: {answered.readline().strip()[:60]}")
                office.start(lost)
                say(f"pc-{lost} comes back")
                office.ring(full)
                idle.settimeout(30)
                try:
                    got = answered.readline()
                except OSError as why:
                    got = type(why).__name__
                answered.close()
                idle.close()
                say(f"  that connection, with nothing asked when the ring grew: {'closed without a word' if got == '' else got.strip()}")
                if got != "":
                    wrong.append("a connection outlived its ring")
                check(f"pc-{lost} back")

                lost, twin, before = pair_lost()
                office.ring(full // 2, without=[lost, twin])
                say(f"  files copied since the loss: {copies() - before}")
                check("without both of a pair")

                office.start(lost)
                office.start(twin)
                say(f"pc-{lost} and pc-{twin} come back")
                office.ring(full)
                check("the pair back")

                office.lose(0)
                say("pc-0, the one people ask from, is lost")
                time.sleep(14)
                meanwhile = node_processes()
                say(f"  node processes on this PC 14 s later: {meanwhile} (nobody could ask a ring without it)")
                if meanwhile:
                    wrong.append("a ring without the PC people ask from")
                office.start(0)
                say("pc-0 comes back")
                office.ring(full)
                check("pc-0 back")
        except SystemExit as why:
            failure = str(why)
        finally:
            office.stop()
            time.sleep(2)
            say(f"all supervisors killed; node processes left: {node_processes()}")
            for k in range(PCS):
                for line in [line for word in ("decides", "given files", "broken off", "not copied", "did not run for", "was not heard for", "could not be sent") for line in office.said(k, word)]:
                    print(f"  pc-{k}: {line}")
        if failure is None and not SLOW:
            verdict()
        write_report(failure, wrong)
        if failure is not None:
            raise SystemExit(failure)
        if wrong:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
