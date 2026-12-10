"""Development-only (ADR 0098 step 5): a ring of eight owners and one session peer (a user) of Qwen3-30B-A3B at the real counts and widths, with synthetic weights, on this machine.

`qwen3-scale-owner.py` starts the owner of one node; the first Qwen3 campaign showed that a limit can also hide on the side of the user, which loads the tokenizer, the table,
the 48 layers of attention and the head, asks the owners for the experts of every layer and writes the report. This script starts eight owners (a ring that the
configuration of the user accepts: 4, 8 or 16; a ring of 4 would hold 1,536 experts a node, over the 1,024 of the expert cache) on the files they would receive, then the user on the files of the first node, which asks for 32 tokens of a prompt twice, and checks the report
as the cloud job does where the model's shape does not matter. Run inside Linux (WSL) from the repository, after `qwen3-scale-rehearsal.py generate|convert WORK`:

    python3 benchmarks/qwen3-scale-user.py OWNER_BINARY USER_BINARY WORK [rows|ring16|ring16defaults|heads16 [profile|teacher[=TOKENS]|lowbit=SETTING|denselow=Q,K,V,O|speculate=K ...]]

`heads16` (ADR 0100): sixteen owners, the attention of every layer asked from all of them (each serves two of the 32 query heads; the session peer keeps no K/V cache), and with `speculate=K` each pass
verifies up to K guessed tokens from the text's own repetitions; `replay` makes the second generation guess what the first produced (every guess right); `headslow=Q,K,V,O` has the owners hold
their heads as low-bit copies of those bits (the text then differs from the plain way's, which is reported and not asserted). After the run the same session peer asks the same owners again the
plain way, and the two generated texts are compared.

`teacher=TOKENS` has the session peer score the text of `.local-lab/qwen-ring16/teacher.txt` (TOKENS a multiple of 64, 256 by default) instead of generating, and checks the score as the cloud job does,
with the vocabulary of Qwen3 (151,936 words) as the bound of the top choices; `lowbit=SETTING` starts the owners with that low-bit setting (needs experts a multiple of 32 wide).
`denselow=Q,K,V,O` holds the session peer's four attention matrices as low-bit copies of those bits (ADR 0098) and has it compute the rows and the output matrix itself (`MESH_LAB_LOCAL_QKV=1`); the report must say so.
`profile` switches on the profile of the 13 phases of a step (ADR 0087) and checks its report as the cloud job does, with the calls of each phase and how much of the step the phases explain.

Needs the files of `qwen3-scale-rehearsal.py ring WORK 8` (made on Windows), `MESH_MOE_CLOUD_LAB=1` and `/opt/mesh-moe-pilot/bootstrap-status` (made here). Synthetic data only: the text it generates means nothing.
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "cloud-pilot/full_checkpoint"))
import resident_job as job  # noqa: E402

owner_bin, user_bin, work = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
# `rows`: the attention output rows from all eight owners and the rows of the prompt from the owners, as the second block of the campaign and the ring of sixteen do.
MODE = sys.argv[4] if len(sys.argv) > 4 else ""
ROWS = MODE in ("rows", "ring16")
HEADS = MODE == "heads16"
REPLAY = "replay" in sys.argv[5:]
HEADSLOW = next((a.partition("=")[2] for a in sys.argv[5:] if a.startswith("headslow=")), "")
SPECULATE = next((int(a.partition("=")[2]) for a in sys.argv[5:] if a.startswith("speculate=")), 0)
RING16 = MODE in ("ring16", "ring16defaults", "heads16")    # `ring16defaults`: sixteen owners with the defaults of ADR 0095 (no output rows from the owners, which a scored text refuses)
OWNERS, EXPERT_ROWS, STEPS, GENERATIONS = (16 if RING16 else 8), 8, 32, 2
QKV = 16 if MODE == "ring16" else 8    # owners that hold the query, key and value rows
PROFILE = "profile" in sys.argv[5:]
TEACHER = next((int(a.partition("=")[2] or 256) for a in sys.argv[5:] if a.split("=")[0] == "teacher"), 0)
LOWBIT = next((a.partition("=")[2] for a in sys.argv[5:] if a.startswith("lowbit=")), "")
DENSELOW = next((a.partition("=")[2] for a in sys.argv[5:] if a.startswith("denselow=")), "")
PFX = "ring%d" % OWNERS
m = job.model_of(dict(model="qwen3-30b-a3b"))
env = {**os.environ, "MESH_MOE_CLOUD_LAB": "1", "MESH_MOE_TEST_MODEL": "1"}
if ROWS:
    env.update(MESH_LAB_OUT_OWNERS="8", MESH_LAB_PROMPT_QKV="1", MESH_LAB_QKV_OWNERS=str(QKV))
if PROFILE:
    env.update(MESH_LAB_STEP_PROFILE="1")
if HEADS:
    env.update(MESH_LAB_ATTENTION_OWNERS="16")
if SPECULATE:
    env.update(MESH_LAB_SPECULATE=str(SPECULATE))
if REPLAY:
    env.update(MESH_LAB_SPECULATE_REPLAY="1")
if DENSELOW:
    env.update(MESH_LAB_DENSE_LOWBIT=DENSELOW, MESH_LAB_LOCAL_QKV="1")
if TEACHER:
    env.update(MESH_LAB_TEACHER_TEXT=str(root / ".local-lab/qwen-ring16/teacher.txt"), MESH_LAB_TEACHER_TOKENS=str(TEACHER))


# The files of the eight nodes, made on Windows by `qwen3-scale-rehearsal.py ring WORK 8` (hard links made from here on this drive cost minutes a node).
shards = [work / (PFX + "-node%d" % k) for k in range(OWNERS)]
if any(len(os.listdir(s)) != 6144 // OWNERS + 152 for s in shards):    # 768 experts, 152 dense and head files a node (listing the files with a stat each is minutes on this drive from WSL)
    raise SystemExit("run `python benchmarks/qwen3-scale-rehearsal.py ring WORK 8` on Windows first")

# The identities, the lab files, the stop file.
Path("/opt/mesh-moe-pilot").mkdir(parents=True, exist_ok=True)
Path("/opt/mesh-moe-pilot/bootstrap-status").touch()
stop = Path("/opt/mesh-moe-pilot/owner-stop")    # the owner accepts exactly this path (report.rs owner_stop_file)
stop.unlink(missing_ok=True)
certs = []
for k in range(OWNERS):
    identity = work / (PFX + "-id%d" % k)
    subprocess.run(["rm", "-rf", str(identity)], check=True)
    subprocess.run([str(owner_bin), "--init-identity", str(identity)], check=True, env=env)
    certs.append(identity / "cert.der")
trust = ",".join(str(c) for c in certs)
address = lambda k: "127.0.0.%d:17881" % (k + 1)  # noqa: E731
owner_env = {**env, "MESH_LAB_EXPERT_THREADS": "4", "MESH_LAB_OWNER_CONNECTIONS": "8", "MESH_LAB_OWNER_STOP_FILE": str(stop)}
if LOWBIT:
    owner_env["MESH_LAB_LOWBIT"] = LOWBIT
if HEADSLOW:
    owner_env["MESH_LAB_DENSE_LOWBIT"] = HEADSLOW
owners, outputs = [], []
for old in work.glob(PFX + "-metrics*.json"):    # the owner writes its metrics to a new file
    old.unlink()
start = time.monotonic()
for k in range(OWNERS):
    out, err = work / (PFX + "-owner%d.out" % k), work / (PFX + "-owner%d.err" % k)
    outputs.append(out)
    args = [str(owner_bin), str(shards[k]), str(work / (PFX + "-id%d" % k)), trust, str(k), str(OWNERS), "2400", address(k), "persistent", "256", str(work / (PFX + "-metrics%d.json" % k)), "--private-lab"]
    owners.append(subprocess.Popen(args, stdout=out.open("w"), stderr=err.open("w"), env=owner_env))
spec = dict(model="qwen3-30b-a3b", owners=OWNERS, qkv_owners=QKV, **(dict(out_owners=8) if ROWS else {}), **(dict(attention_owners=16) if HEADS else {}), **(dict(dense_lowbit=HEADSLOW) if HEADSLOW else {}))
problems, ready = [], {}
try:
    for k in range(OWNERS):
        while not (outputs[k].is_file() and outputs[k].read_text().endswith("\n")):
            if owners[k].poll() is not None:
                raise SystemExit("owner %d ended (exit %s): %s" % (k, owners[k].returncode, (work / (PFX + "-owner%d.err" % k)).read_text()[-1200:]))
            if time.monotonic() - start > 1500:
                raise SystemExit("owner %d not ready in 25 minutes" % k)
            time.sleep(2)
        state = json.loads(outputs[k].read_text().splitlines()[0])["state"]
        held = [i for i in range(m.total_experts) if i % OWNERS == k]
        if state["resident"]["expert_ids"] != held:
            problems.append("owner %d expert ids" % k)
        if state.get("dense_rows") != job.expected_dense_rows(m, spec, k, True):
            problems.append("owner %d dense rows" % k)
        held_heads = state.get("attention")
        if HEADS and not (isinstance(held_heads, dict) and held_heads.get("layers") == m.layers and held_heads.get("calls") == 0 and held_heads.get("open_sessions") == 0 and held_heads.get("dense_lowbit") == (HEADSLOW or None)):
            problems.append("owner %d attention heads" % k)
        if not HEADS and held_heads is not None:
            problems.append("owner %d attention heads unasked" % k)
        ready[k] = round(time.monotonic() - start, 1)
    print(json.dumps(dict(owners_ready_seconds=ready, problems=list(problems))), flush=True)

    # The user: on the files and the identity of node 0, asking the eight owners over the loopback.
    config = work / (PFX + "-all.json")
    config.write_text(json.dumps(dict(format="mesh-resident-all-v1", transport="persistent", owners=[dict(shard=k, address=address(k), trust_cert=str(certs[k])) for k in range(OWNERS)])))
    prompt = job.BATCH_PROMPTS[0]
    args = [str(user_bin), str(shards[0]), prompt, str(STEPS), str(GENERATIONS), "0", str(work / (PFX + "-id0")), str(config), "2400", "--cloud-lab"]
    child = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    peak = dict(VmRSS=0, RssAnon=0, VmHWM=0)

    def watch():
        while child.poll() is None:
            try:
                for line in Path("/proc/%d/status" % child.pid).read_text().splitlines():
                    key, _, value = line.partition(":")
                    if key in peak:
                        peak[key] = max(peak[key], int(value.split()[0]) // 1024)
            except OSError:
                pass
            time.sleep(0.5)
    threading.Thread(target=watch, daemon=True).start()
    began = time.monotonic()
    stdout, stderr = child.communicate(timeout=3000)
    seconds = round(time.monotonic() - began, 1)
    if child.returncode:
        raise SystemExit("the session peer failed (exit %s) after %s s: %s" % (child.returncode, seconds, stderr[-1500:]))
    value = json.loads(stdout)
    if TEACHER:
        score = value.get("teacher") or {}
        chunks = TEACHER // 64
        costs, tops = score.get("costs"), score.get("tops")
        teacher_checks = {
            "chunks": score.get("chunks") == chunks, "positions": score.get("positions") == chunks * 56, "no_tokens_generated": value.get("tokens") == 0 and value.get("logits_sha256") is None and value.get("generations") == [],
            "nll": isinstance(score.get("mean_nll"), float) and 0 < score["mean_nll"] < 20, "top1": isinstance(score.get("top1_agreement"), float) and 0 <= score["top1_agreement"] <= 1,
            "costs": isinstance(costs, list) and len(costs) == score.get("positions") and all(isinstance(c, (int, float)) and 0 <= c < 60 for c in costs),
            "tops_below_the_vocabulary": isinstance(tops, list) and len(tops) == score.get("positions") and all(type(x) is int and 0 <= x < m.vocab for x in tops),
            "qkv": (((value.get("qkv") or {}).get("steps") == 0) if DENSELOW else ((value.get("qkv") or {}).get("steps", 0) > 0 and (value.get("qkv") or {}).get("wall_ms", 0) > 0)),
            "qkv_mode": value.get("qkv_mode") == ("local" if DENSELOW else "owners"), "dense_lowbit": value.get("dense_lowbit") == (DENSELOW or None),
            "prompt_rows_off": not (value.get("prompt_qkv") or {}).get("on", False),
        }
        problems += [name for name, ok in teacher_checks.items() if not ok]
        print(json.dumps(dict(user_seconds=seconds, peak_process_mib=peak, positions=score.get("positions"), mean_nll=score.get("mean_nll"), top1_agreement=score.get("top1_agreement"),
                              largest_top=max(tops) if tops else None, tops_above_olmoes_50304=sum(1 for x in tops if x >= 50304) if tops else None, vocabulary=m.vocab, problems=problems), default=str)[:3000])
        sys.exit(1 if problems else 0)
    checks = {
        "schema": value.get("schema") == "mesh-resident-user-v1", "dense_weights": value.get("dense_weights") == "bf16", "head_mode": value.get("head_mode") == "sharded",
        "expert_requests": value.get("expert_requests") == "pipelined", "dense_backend": value.get("dense_backend") == "Faer", "qkv_mode": value.get("qkv_mode") == ("attention" if HEADS else "local" if DENSELOW else "owners"),
        "dense_lowbit": value.get("dense_lowbit") == (DENSELOW or None),
        "qkv_owners": value.get("qkv_owners") == QKV, "qkv_steps": ((value.get("qkv") or {}).get("steps") == 0) if (DENSELOW or HEADS) else ((value.get("qkv") or {}).get("steps") in (GENERATIONS * (STEPS - 1) * m.layers, GENERATIONS * STEPS * m.layers)),
        "out_rows": (value.get("out_owners", 0) == 8 and (value.get("out") or {}).get("steps") in (GENERATIONS * (STEPS - 1) * m.layers, GENERATIONS * STEPS * m.layers) and (value.get("out") or {}).get("wall_ms", 0) > 0) if ROWS else not value.get("out_owners", 0),
        "prompt_rows": ((value.get("prompt_qkv") or {}).get("on") is True and (value.get("prompt_qkv") or {}).get("calls") == GENERATIONS * m.layers) if ROWS else not (value.get("prompt_qkv") or {}).get("on", False),
    }
    # The attention by heads and the guessed tokens (ADR 0100), as the cloud job checks them.
    attention, speculation = value.get("attention") or {}, value.get("speculation") or {}
    chunks = -(-len(value.get("prompt_tokens") or [0]) // 16)
    wanted_calls = m.layers * (GENERATIONS * chunks + speculation.get("passes", -1)) if SPECULATE else m.layers * GENERATIONS * STEPS
    checks["attention"] = (attention.get("owners") == 16 and attention.get("calls") == wanted_calls and attention.get("wall_ms", 0) > 0 and speculation.get("k") == SPECULATE) if HEADS \
        else (attention.get("owners") == 0 and attention.get("calls") == 0 and speculation.get("passes") == 0)
    replay = speculation.get("replay") or {}
    if HEADS:
        checks["replay"] = (replay.get("on") is True and 0 < replay.get("passes", 0) <= speculation.get("passes", 0) and 0 <= replay.get("accepted", -1) <= replay.get("drafted", -2)) if REPLAY \
            else replay.get("on") is False
    if SPECULATE:
        checks["speculation"] = (speculation.get("passes", 0) > 0 and 0 <= speculation.get("accepted", -1) <= speculation.get("drafted", -2) <= speculation["passes"] * SPECULATE
                                 and value.get("tokens") == STEPS * GENERATIONS)
    # The same owners, the same prompt, the plain way: the text must be the one the attention by heads gave.
    print(json.dumps(dict(stage="the run with the heads", attention=attention, speculation=speculation, tokens=value.get("tokens"), tokens_per_second=value.get("tokens_per_second"), step_ms=value.get("step_ms"),
                          generations=value.get("generations"), head=value.get("head"))), flush=True)
    same_text = None
    if HEADS:
        plain_env = {k: v for k, v in env.items() if k not in ("MESH_LAB_ATTENTION_OWNERS", "MESH_LAB_SPECULATE", "MESH_LAB_SPECULATE_REPLAY")}
        plain = subprocess.run(args, capture_output=True, text=True, env=plain_env, timeout=3000)
        if plain.returncode:
            raise SystemExit("the plain session peer failed (exit %s): %s" % (plain.returncode, plain.stderr[-1500:]))
        plain_value = json.loads(plain.stdout)
        a, b = value.get("generated_tokens") or [], plain_value.get("generated_tokens") or []
        same_text = dict(same=a == b, tokens=len(a), first_difference=next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None),
                         attention_tokens_per_second=value.get("tokens_per_second"), plain_tokens_per_second=plain_value.get("tokens_per_second"),
                         attention_step_ms=value.get("step_ms"), plain_step_ms=plain_value.get("step_ms"))
    table = None
    if PROFILE:
        sp = value.get("step_profile") or {}
        prompt_p, decode_p = sp.get("prompt") or {}, sp.get("decode") or {}
        phases = decode_p.get("phases") or {}
        # as the cloud job checks it (resident_job.py): both parts, every phase, the generations and the steps, the calls of the head
        checks["profile_shape"] = bool(prompt_p and decode_p and prompt_p.get("generations") == GENERATIONS and decode_p.get("steps") == GENERATIONS * (STEPS - 1)
                                       and all(set(p.get("phases") or {}) == set(job.PROFILE_PHASES) and p.get("wall_ms", 0) > 0 for p in (prompt_p, decode_p))
                                       and phases["head"].get("calls") == decode_p["steps"] and prompt_p["phases"]["head"].get("calls") == GENERATIONS)
        # the rule of ADR 0087: the phases of a decode step add up to at least 90% of its wall time
        explained = sum(v["ms"] for v in phases.values()) / decode_p["wall_ms"] if phases and decode_p.get("wall_ms") else 0
        checks["profile_explains_90"] = explained >= 0.9
        steps = decode_p.get("steps") or 1
        table = {"explained": round(explained, 3), "decode_step_ms": round(decode_p.get("wall_ms", 0) / steps, 2),
                 "per_step_ms_and_calls_per_step": {k: [round(v["ms"] / steps, 3), round(v["calls"] / steps, 2)] for k, v in phases.items()}}
    else:
        checks["no_profile"] = value.get("step_profile") is None
    problems += [name for name, ok in checks.items() if not ok]
    if same_text is not None:
        # With low-bit heads the text may differ from the exact way's; it is reported, not asserted.
        if not HEADSLOW:
            checks["same_text_as_the_plain_way"] = same_text["same"] and same_text["tokens"] == STEPS
    summary = {k: value[k] for k in ("schema","attention","speculation", "dense_weights", "dense_lowbit", "dense_bytes", "dense_initialization_ms", "head_mode", "qkv_mode", "qkv_owners", "tokens_per_second", "tokens", "text", "identical", "first_token_ms", "generated_text") if k in value}
    print(json.dumps(dict(user_seconds=seconds, peak_process_mib=peak, report_keys=sorted(value)[:60], summary=summary, profile=table, text_against_plain=same_text, problems=problems), default=str)[:7000])
    sys.exit(1 if problems else 0)
finally:
    stop.touch()
    for o in owners:
        try:
            o.wait(timeout=30)
        except subprocess.TimeoutExpired:
            o.kill()
