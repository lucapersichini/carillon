"""R1: THE PC'S KEY ON A NODE'S CONVERSATION PORT, tried on one PC. Node files of a ring of 2 are written from the random stand-in (`qwen36-standin.py`: the real widths, four layers); two nodes over loopback are started three
times: without a key, with `--converse-key-file FILE`, and with a file that holds no key. What is asked of the port of node 0, and what it must answer, is checked; the tokens written after a key are compared with those of
the ring that has none. Nothing is measured: the random weights say nothing of the real model, and the times of a start of two nodes on a laptop are not what a PC will do.

    python qwen36-standin.py STANDIN_DIR
    cargo build --release -p mesh-model --example qwen36-ring-bundle
    cargo build --release -p mesh-peer --features real-model --example qwen-ring-node
    python qwen36-local-key-local.py NODE_PROGRAM BUNDLE_PROGRAM STANDIN_DIR [--work FOLDER]

Checked, on a node with a key: a request line with no key before it, a login with another key, and a login that is not one (a key of 63 digits, with a request written after it) are each answered by one line of error and
the end of the connection; the right key, then the request, in one write or in two, gets the tokens of the ring that has none; a login in a connection to a node WITHOUT a key is left out and the request is answered; a key
file that does not exist is made by the nodes, as 64 hexadecimal digits; one that holds something else is refused at the start and not replaced.
"""

import json
import pathlib
import random
import secrets
import socket
import subprocess
import sys
import tempfile
import time

NODE, BUNDLE, STANDIN = (str(pathlib.Path(a).resolve()) for a in sys.argv[1:4])
WORK = sys.argv[sys.argv.index("--work") + 1] if "--work" in sys.argv else None
PORT, CONVERSE, TOKENS, WAIT = 36000, 36900, 24, 300
CHECKS = []


def check(what, good, detail=""):
    CHECKS.append(bool(good))
    print(f"  {'ok  ' if good else 'FAIL'} {what}" + (f": {detail}" if detail and not good else ""), flush=True)


def ring(work, files, name, key_file=None):
    """Two nodes; returns their processes once node 0 takes requests (None for the second if a node ended: the log's end is then given)."""
    processes = []
    for me in range(2):
        command = [NODE, "--bundle", str(files), "--nodes", "2", "--me", str(me), "--hosts", "127.0.0.1,127.0.0.1", "--bind", "127.0.0.1", "--base-port", str(PORT),
                   "--secret", "ab" * 32, "--no-placement", "--busy-poll", "0", "--wire", "int4", "--startup-secs", "60", "--converse", f"127.0.0.1:{CONVERSE}"]
        if key_file is not None:
            command += ["--converse-key-file", str(key_file)]
        log = open(work / f"{name}-{me}.log", "w")
        processes.append((subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log))
    return processes


def wait_for_port(work, name, processes):
    first = work / f"{name}-0.log"
    began = time.time()
    while "takes requests" not in first.read_text(errors="replace"):
        if time.time() - began > WAIT or any(p.poll() is not None for p, _ in processes):
            raise SystemExit(f"the ring {name} did not start:\n" + first.read_text(errors="replace")[-1500:])
        time.sleep(0.05)


def stop(processes):
    for process, log in processes:
        if process.poll() is None:
            process.kill()
        process.wait()
        log.close()


def lines_of(link, count=100):
    reader = link.makefile("r", encoding="utf-8")
    got = []
    try:
        for _ in range(count):
            line = reader.readline()
            if not line:
                break
            got.append(json.loads(line))
            if "done" in got[-1] or "error" in got[-1]:
                break
    except OSError as why:
        got.append({"reset": type(why).__name__})
    return got


REFUSALS = []


def talk(sends, pause=0.0):
    """The lines a connection to the port is given (each written alone, `pause` seconds apart), and the lines of answer it gets before the end of what it asks. After a line of error the connection is read to its end, and
    where there is no pause the seconds from the first line written to the line of error and to the end are noted in REFUSALS."""
    with socket.create_connection(("127.0.0.1", CONVERSE), timeout=WAIT) as link:
        began = time.time()
        for line in sends:
            link.sendall(line.encode())
            time.sleep(pause)
        got = lines_of(link, TOKENS + 10)
        if got and "error" in got[-1]:
            said = time.time() - began
            link.settimeout(10)
            try:
                while link.recv(4096):
                    pass
            except OSError:
                pass
            if not pause:
                REFUSALS.append((round(said, 3), round(time.time() - began, 3)))
        return got


def request(prompt):
    """A reset and the request: the conversation begins again, so that every ring and every connection is asked the same thing."""
    return json.dumps({"reset": True}) + "\n" + json.dumps({"append": prompt, "max_new": TOKENS}) + "\n"


def login(key):
    return json.dumps({"key": key}) + "\n"


def main():
    random.seed(5)
    vocabulary = json.loads((pathlib.Path(STANDIN) / "config.json").read_text())["vocab_size"]
    prompt = [random.randrange(100, vocabulary) for _ in range(60)]
    with tempfile.TemporaryDirectory(dir=WORK, ignore_cleanup_errors=True) as folder:
        work = pathlib.Path(folder)
        files = work / "files-2"
        subprocess.run([BUNDLE, STANDIN, str(files), "--nodes", "2"], check=True, capture_output=True)
        key_file = work / "pc" / "local-key"

        print("a ring with no key")
        processes = ring(work, files, "plain")
        try:
            wait_for_port(work, "plain", processes)
            plain = talk([request(prompt)])
            tokens = [line["token"] for line in plain if "token" in line]
            check("a request is answered", len(tokens) == TOKENS and plain[-1].get("done"), str(plain[-2:]))
            offered = talk([login(secrets.token_hex(32)), request(prompt)])
            check("a login offered to it is left out, and the request is answered by the same tokens", [l["token"] for l in offered if "token" in l] == tokens, str(offered[:2]))
        finally:
            stop(processes)

        print("a ring with a key (the file is made by the node)")
        check("there is no file yet", not key_file.exists())
        processes = ring(work, files, "keyed", key_file)
        try:
            wait_for_port(work, "keyed", processes)
            made = key_file.read_text()
            check("the file was made, 64 hexadecimal digits", len(made) == 64 and all(c in "0123456789abcdef" for c in made), repr(made[:80]))
            words = talk([request(prompt)])
            check("a request with no key before it is refused, and the connection ends", len(words) == 1 and "PC's key first" in words[0].get("error", ""), str(words))
            words = talk([login(secrets.token_hex(32)), request(prompt)])
            check("another key is refused, with the words said", len(words) == 1 and words[0].get("error") == "this is not the PC's key", str(words))
            # a request that follows the refusal, a moment after: the refusal's words are still what is read
            words = talk([login("0" * 63), request(prompt)], pause=0.2)
            check("a login of 63 digits is not one: refused, and the words arrive though more was written", len(words) == 1 and "PC's key first" in words[0].get("error", ""), str(words))
            words = talk([login(made.upper()), request(prompt)])
            check("the right key (written in capitals), then the request in one write: the same tokens as the ring with none", [l["token"] for l in words if "token" in l] == tokens, str(words[:2]))
            words = talk([login(made), request(prompt)], pause=0.3)
            check("and in two writes", [l["token"] for l in words if "token" in l] == tokens, str(words[:2]))
            check("the node's log says each refusal", sum("was refused" in line for line in (work / "keyed-0.log").read_text(errors="replace").splitlines()) >= 3)
        finally:
            stop(processes)

        print("a key file that holds something else")
        bad = work / "pc" / "bad-key"
        bad.write_text("not a key")
        process = subprocess.run([NODE, "--bundle", str(files), "--nodes", "2", "--me", "0", "--hosts", "127.0.0.1,127.0.0.1", "--bind", "127.0.0.1", "--base-port", str(PORT + 50),
                                  "--secret", "ab" * 32, "--converse", f"127.0.0.1:{CONVERSE + 1}", "--converse-key-file", str(bad)], capture_output=True, text=True, timeout=120)
        check("the node refuses to start, and says which file", process.returncode != 0 and "--converse-key-file" in (process.stderr + process.stdout), (process.stderr + process.stdout)[-300:])
        check("and the file is not replaced", bad.read_text() == "not a key")

    print(f"refused connections, seconds to the line of error and to the end of the connection, writes without a pause: {REFUSALS}")
    print(f"{CHECKS.count(True)} of {len(CHECKS)} checks passed")
    return 0 if CHECKS and all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
