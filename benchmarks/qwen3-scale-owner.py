"""Development-only (ADR 0098 step 5): the owner of node 0 of a ring of sixteen, started on this Linux machine on the files that node would receive of the model at the
real sizes with synthetic weights (benchmarks/qwen3-scale-rehearsal.py), and the first report of the owner checked as the cloud job checks it.

The first Qwen3 campaign failed at exactly this point. Run inside Linux (WSL), from the repository:

    python3 benchmarks/qwen3-scale-owner.py OWNER_BINARY NODE0_DIRECTORY

The owner needs `MESH_MOE_CLOUD_LAB=1` and a file the cloud nodes have (`/opt/mesh-moe-pilot/bootstrap-status`); this script makes them. Synthetic data only.
"""
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "cloud-pilot/full_checkpoint"))
import resident_job as job  # noqa: E402

binary, shard_root = Path(sys.argv[1]), Path(sys.argv[2])
EXPERT_ROWS = 8      # the rehearsal's experts are 8 rows wide (the model's are 768)
m = job.model_of(dict(model="qwen3-30b-a3b"))
work = Path("/tmp/qwen-owner-rehearsal")
work.mkdir(exist_ok=True)
identity = work / "identity"
shutil.rmtree(identity, ignore_errors=True)
subprocess.run([str(binary), "--init-identity", str(identity)], check=True, env={**os.environ, "MESH_MOE_CLOUD_LAB": "1"})
Path("/opt/mesh-moe-pilot").mkdir(parents=True, exist_ok=True)
Path("/opt/mesh-moe-pilot/bootstrap-status").touch()
stop = Path("/opt/mesh-moe-pilot/owner-stop")    # the owner accepts exactly this path (report.rs owner_stop_file)
stop.unlink(missing_ok=True)
spec = dict(model="qwen3-30b-a3b", owners=16, replicas=True)    # the defaults of the job: qkv rows from eight owners, none of the output rows
env = {**os.environ, "MESH_MOE_CLOUD_LAB": "1", "MESH_MOE_TEST_MODEL": "1", "MESH_LAB_EXPERT_THREADS": "4", "MESH_LAB_OWNER_CONNECTIONS": "8", "MESH_LAB_OWNER_STOP_FILE": str(stop), "MESH_LAB_REPLICAS": "1"}
args = [str(binary), str(shard_root), str(identity), str(identity / "cert.der"), "0", "16", "2400", "127.0.0.1:17881", "persistent", "256", str(work / "metrics.json"), "--private-lab"]
start = time.monotonic()
child = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
lines = queue.Queue()
threading.Thread(target=lambda: lines.put(child.stdout.readline()), daemon=True).start()
try:
    line = lines.get(timeout=900)
    if not line:
        raise SystemExit("the owner did not report ready (exit %s): %s" % (child.poll(), child.communicate(timeout=20)[1][-1500:]))
    ready = json.loads(line)
    seconds = time.monotonic() - start
    state = ready["state"]
    held = [i for i in range(m.total_experts) if i % 16 in (0, 15)]
    problems = []
    if state["resident"]["expert_ids"] != held:
        problems.append("expert ids")
    # The experts here are 8 rows wide, outside the 256..1024 in which the automatic backend takes the original BF16 words (catalog_provider.rs): it runs them as F32
    # (4 bytes a weight), and the report must say exactly that. The real experts are 768 wide, inside it: the cloud job checks `OriginalBf16(Auto)` and 2-byte words there.
    if state["resident"]["payload_bytes"] != len(held) * 3 * EXPERT_ROWS * m.hidden * 4:
        problems.append("payload bytes %s" % state["resident"]["payload_bytes"])
    if state["backend"] != "F32(Faer)":
        problems.append("backend %s" % state["backend"])
    if state.get("expert_threads") != 4 or state.get("approximation") is not None or state.get("neuron_select"):
        problems.append("threads/approximation %s %s" % (state.get("expert_threads"), state.get("approximation")))
    wanted = job.expected_dense_rows(m, spec, 0, True)
    if state.get("dense_rows") != wanted:
        problems.append("dense rows: %d reported, %d expected" % (len(state.get("dense_rows") or []), len(wanted)))
    layout = state.get("resident_layout") or {}
    if layout.get("name") != "split12":
        problems.append("layout %s" % layout)
    # The memory of this process (the cgroup that the report reads is the whole Linux machine here): the anonymous part is what the node's limit counts.
    status = {k: int(v.split()[0]) // 1024 for k, v in (l.split(":", 1) for l in Path("/proc/%d/status" % child.pid).read_text().splitlines()) if k in ("VmRSS", "RssAnon", "RssFile")}
    print(json.dumps(dict(ready_seconds=round(seconds, 1), experts=len(held), dense_rows=len(wanted), layout=layout, resident_bytes=state["resident"].get("resident_bytes"),
                          process_mib=status, problems=problems)))
    sys.exit(1 if problems else 0)
finally:
    stop.touch()
    try:
        child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        child.kill()
