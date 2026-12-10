"""What the coding check's scripts share: the tasks (tasks/t*.py), and running one solution against a task's hidden checks in the WSL sandbox (sandbox.sh).

A task file defines:
    ID      a stable name, "t01-...";        TIER   1 (a small function) .. 4 (fix a bug in given code)
    ENTRY   the names the solution must define (functions or classes)
    PROMPT  the text the model gets (it must name every ENTRY with its signature and say what to return or raise)
    REFERENCE  a correct solution (source text): it must pass check()
    MUTANTS    wrong solutions (source texts) a careless answer might give: each must FAIL check()
    check(ns)  the hidden checks: `ns` is the solution's namespace; raise AssertionError on a failure
Tasks are plain Python 3.10 with the standard library only. Nothing here runs a model's code outside the sandbox.
"""
import concurrent.futures
import importlib.util
import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE / "tasks"
DISTRO = "Ubuntu-22.04"
SECONDS = 20


def load_task(path):
    spec = importlib.util.spec_from_file_location("task_" + path.stem.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("ID", "TIER", "ENTRY", "PROMPT", "REFERENCE", "MUTANTS", "check"):
        if not hasattr(module, name):
            raise ValueError("%s: no %s" % (path.name, name))
    module.PATH = path
    return module


def load_tasks():
    tasks = [load_task(p) for p in sorted(TASKS.glob("t*.py"))]
    ids = [t.ID for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate task ids")
    return tasks


def to_wsl(path):
    p = str(Path(path).resolve())
    m = re.match(r"^([A-Za-z]):\\(.*)$", p)
    if not m:
        raise ValueError("not a drive path: " + p)
    return "/mnt/%s/%s" % (m.group(1).lower(), m.group(2).replace("\\", "/"))


def stage_root():
    """A folder for the files handed to the sandbox, outside the repository's committed files (.local-lab is ignored)."""
    root = HERE.parents[2] / ".local-lab" / "qwen36-coding" / "stage"
    root.mkdir(parents=True, exist_ok=True)
    return root


def run_one(task, source, seconds=SECONDS):
    """Runs `source` against `task` in the sandbox; returns a dict with ok, error, and what the sandbox said."""
    folder = stage_root() / uuid.uuid4().hex
    folder.mkdir()
    try:
        shutil.copyfile(HERE / "runner.py", folder / "runner.py")
        shutil.copyfile(task.PATH, folder / "task.py")
        (folder / "solution.py").write_text(source, encoding="utf-8")
        script = (HERE / "sandbox.sh").read_text(encoding="utf-8").replace("\r", "")
        (folder / "sandbox.sh").write_bytes(script.encode("utf-8"))
        command = ["wsl", "-d", DISTRO, "-u", "root", "--", "bash", to_wsl(folder / "sandbox.sh"), to_wsl(folder), str(seconds)]
        done = subprocess.run(command, capture_output=True, timeout=seconds + 60, env=dict(os.environ, WSL_UTF8="1"))
        stdout = done.stdout.decode("utf-8", "replace")
        lines = [line for line in stdout.splitlines() if line.startswith("RESULT ")]
        if lines:
            result = json.loads(lines[-1][len("RESULT "):])
        else:
            result = {"ok": False, "error": "no result (exit %d%s)" % (done.returncode, ", time limit" if done.returncode in (124, 137) else "")}
        result["exit"] = done.returncode
        if done.stderr:
            result["stderr"] = done.stderr.decode("utf-8", "replace")[-400:]
        return result
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def run_many(jobs, workers=4):
    """jobs: list of (key, task, source); returns {key: result}."""
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(run_one, task, source): key for key, task, source in jobs}
        return {futures[f]: f.result() for f in concurrent.futures.as_completed(futures)}


FENCE = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)


def extract_code(text, entry=()):
    """The solution in a model's answer: the last fenced block that defines every name of `entry` (as `def NAME` or `class NAME`), else the last one that defines any function or class,
    else the last fenced block; None if there is no fenced block (an answer cut off inside its block has none). Any thinking before `</think>` is dropped first."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    blocks = FENCE.findall(text)
    if not blocks:
        return None

    def defines(block, name):
        return re.search(r"^\s*(async\s+def|def|class)\s+%s\b" % re.escape(name), block, re.M) is not None
    complete = [b for b in blocks if entry and all(defines(b, n) for n in entry)]
    defining = [b for b in blocks if re.search(r"^\s*(def|class) ", b, re.M)]
    return (complete or defining or blocks)[-1]
