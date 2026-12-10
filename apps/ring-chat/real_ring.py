"""A ring of the real node program on this PC, for `check_real_ring.py` and `check_long_context.py`: `nodes` processes of
`qwen-ring-node` over loopback, with a small random checkpoint (`small_standin.py`). What the ring writes means nothing.
"""

import contextlib
import pathlib
import subprocess
import sys
import time

from ring_link import RingLink


@contextlib.contextmanager
def running(program, standin, nodes, port, work, run=0, extra=(), silence=120):
    """The ring started and ready, and a link to its first node: `with running(...) as ring:`. At the end every node is
    asked to quit (unless the caller has ended them all) and then ended; `ring.ended_well` says whether they all ended by
    themselves. `port` and `run` give the nodes' ports (a later run on the same ports can be refused by Windows for a
    while) and the converse port is `port + 90`."""
    work = pathlib.Path(work)
    address = f"127.0.0.1:{port + 90}"
    logs, processes, ring = [], [], None
    try:
        for me in range(nodes):
            # no secret: every node talks and listens on this PC's own addresses only
            command = [program, "--model", standin, "--nodes", str(nodes), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * nodes),
                       "--bind", "127.0.0.1", "--base-port", str(port + run * 100), "--no-placement",
                       "--startup-secs", "300", "--converse", address, "--state-dir", str(work / "state")] + list(extra)
            log = open(work / f"node-{run}-{me}.log", "w")
            logs.append(log)
            processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        deadline = time.time() + 300
        while "takes requests" not in (work / f"node-{run}-0.log").read_text(errors="replace"):
            if time.time() > deadline or any(p.poll() is not None for p in processes):
                raise SystemExit("the ring did not start:\n" + "\n".join((work / f"node-{run}-{i}.log").read_text(errors="replace") for i in range(nodes)))
            time.sleep(0.2)
        ring = RingLink(address, silence=silence)
        ring.processes, ring.log = processes, work / f"node-{run}-0.log"
        try:
            yield ring
        except BaseException:
            # the nodes' own words, before the folder goes: why a ring died
            for me, process in enumerate(processes):
                text = (work / f"node-{run}-{me}.log").read_text(errors="replace").strip().splitlines()[-6:]
                print(f"node {me}: {'running' if process.poll() is None else f'ended with {process.poll()}'}; last lines: {text}", file=sys.stderr, flush=True)
            raise
        if any(p.poll() is None for p in processes):
            ring._ask({"quit": True})
        try:
            ring.ended_well = all(p.wait(timeout=60) == 0 for p in processes)
        except subprocess.TimeoutExpired:
            ring.ended_well = False
    finally:
        if ring is not None:
            ring.close()
        for process in processes:
            if process.poll() is None:
                process.kill()
        for log in logs:
            log.close()


def resident_mb(pid):
    """The memory a process holds in RAM, in MB (None where it cannot be read)."""
    try:
        import psutil
        return psutil.Process(pid).memory_info().rss / 2**20
    except ImportError:
        pass
    except Exception:
        return None
    try:
        if sys.platform == "win32":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True, check=True).stdout
            return int("".join(c for c in out.strip().split('","')[-1] if c.isdigit())) / 1024
        for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError, subprocess.CalledProcessError):
        pass
    return None
