"""Runs ONE solution against ONE task's hidden checks and prints one line `RESULT {json}`. It is started by `sandbox.sh` inside the sandbox (no network, no Windows drives, a
memory and time limit, an unprivileged user, nothing writable that can be executed); never run it on a model's code outside that.

    python3 -I runner.py TASK.py SOLUTION.py SECONDS

The solution's source is executed in a fresh namespace, then the task's `check(ns)` is called with that namespace; an AssertionError (or any other exception) is a failure. The solution's own
printing is kept away from the result line. Python 3.10 (the WSL Ubuntu 22.04 of the build tools) or later.
"""
import importlib.util
import io
import json
import signal
import sys
import traceback


def main():
    task_path, solution_path, seconds = sys.argv[1], sys.argv[2], int(sys.argv[3])
    spec = importlib.util.spec_from_file_location("task", task_path)
    task = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task)
    with open(solution_path, encoding="utf-8") as f:
        source = f.read()
    out = sys.stdout
    captured = io.StringIO()
    result = {"ok": False}
    if hasattr(signal, "alarm"):
        def out_of_time(signum, frame):
            raise TimeoutError("time limit of %d s" % max(1, seconds - 2))
        signal.signal(signal.SIGALRM, out_of_time)
        signal.alarm(max(1, seconds - 2))  # before the sandbox's own kill, so the result line is still written
    sys.stdout = captured
    try:
        namespace = {"__name__": "solution"}
        exec(compile(source, "solution.py", "exec"), namespace)
        missing = [name for name in task.ENTRY if name not in namespace]
        if missing:
            result["error"] = "missing: " + ", ".join(missing)
        else:
            task.check(namespace)
            result["ok"] = True
    except BaseException as e:  # SystemExit and KeyboardInterrupt count as failures too
        result["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
        result["where"] = traceback.format_exc(limit=-3)[-600:]
    finally:
        if hasattr(signal, "alarm"):
            signal.alarm(0)
        sys.stdout = out
    result["printed_chars"] = len(captured.getvalue())
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
