"""Analyze the fixed-trace session load; standard library only, no network/model I/O."""
import csv
import json
import math
import statistics
import sys
from pathlib import Path


def distribution(values):
    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError("nonempty finite measurements required")
    ordered = sorted(values)
    return {"samples": len(values), "min": ordered[0], "mean": statistics.mean(values),
            "p50": ordered[math.ceil(len(ordered)*.5)-1],
            "p95": ordered[math.ceil(len(ordered)*.95)-1], "max": ordered[-1]}


def analyze(data):
    if data["schema"] != "repeated-session-load-v1":
        raise ValueError("unsupported load schema")
    server = data["server"]
    rounds = data["rounds"]
    expected = 6*rounds+2
    if len(data["clients"]) != 3 or len(server["events"]) != expected:
        raise ValueError("incomplete numerical trajectories")
    if server["final_sessions"] or server["final_kv_bytes"] or server["peak_contexts"] != 3:
        raise ValueError("context accounting mismatch")
    if server["peak_kv_bytes"] > 2*1024*1024 or server["failed_steps"] != 1:
        raise ValueError("budget/failure accounting mismatch")
    live=set()
    admitted=set()
    per_context=server["peak_kv_bytes"]//3
    for event in server["lifecycle"]:
        ordinal=event["session_ordinal"]
        if event["action"]=="admitted":
            if ordinal in admitted: raise ValueError("reused context ordinal")
            admitted.add(ordinal);live.add(ordinal)
        elif event["action"]=="removed":
            if ordinal not in live: raise ValueError("removed absent context")
            live.remove(ordinal)
        else: raise ValueError("unknown context lifecycle action")
        if event["contexts"]!=len(live) or event["kv_bytes"]!=len(live)*per_context:
            raise ValueError("context lifecycle payload mismatch")
    if live or len(admitted)!=3*rounds+3:
        raise ValueError("incomplete context lifecycle")
    dispatch = server["dispatch"]
    if len(dispatch) != server["stats"]["processed"] or len(dispatch) > 256:
        raise ValueError("dispatch budget/count mismatch")
    by_key = {(s["owner_ordinal"], s["sequence"]): s for s in dispatch}
    if len(by_key) != len(dispatch):
        raise ValueError("duplicate backend request")
    reports = []
    main_keys = set()
    main_dispatch_keys = set()
    for client in data["clients"]:
        base = client["sequence_base"]
        opened = [s for s in dispatch if s["sequence"] == base and s["code"] == "Opened"]
        if len(opened) != 1 or len(client["predictions"]) != 2*rounds:
            raise ValueError("client admission/trajectory mismatch")
        owner = opened[0]["owner_ordinal"]
        records = []
        for prediction in client["predictions"]:
            key = (owner, prediction["sequence"])
            sample = by_key[key]
            if sample["code"] != "Token" or sample["position"] != prediction["position"]+1:
                raise ValueError("client/backend correlation mismatch")
            if prediction["next_token_id"] != [806, 2181][prediction["position"]]:
                raise ValueError("native prediction mismatch")
            main_keys.add(key)
            records.append((sample, prediction))
        main_dispatch = [s for s in dispatch if s["owner_ordinal"]==owner and base <= s["sequence"] < base+7*rounds]
        if len(main_dispatch)!=7*rounds:
            raise ValueError("missing main control dispatch")
        main_dispatch_keys.update((s["owner_ordinal"],s["sequence"]) for s in main_dispatch)
        reports.append({"owner_ordinal": owner,
                        "main_backend_dispatches":len(main_dispatch),
                        "all_main_backend_queue_ms":distribution([s["queue_ms"] for s in main_dispatch]), "delay_ms": client["delay_ms"],
                        "predictions": len(records), "client_wall_ms": client["wall_ms"],
                        "next_rpc_ms": distribution([p["wall_ms"] for _, p in records]),
                        "queue_ms": distribution([s["queue_ms"] for s, _ in records]),
                        "backend_ms": distribution([s["backend_ms"] for s, _ in records]),
                        "unattributed_control_residual_ms": distribution([
                            p["wall_ms"]-s["queue_ms"]-s["backend_ms"] for s, p in records])})
    if len({r["owner_ordinal"] for r in reports}) != 3:
        raise ValueError("client owners are not distinct")
    owners = [s["owner_ordinal"] for s in dispatch if (s["owner_ordinal"],s["sequence"]) in main_keys]
    if len(owners) != 6*rounds or server["remote_calls"] != 115*(3*rounds+1)+1:
        raise ValueError("missing main dispatch/remote attempts")
    if server["stats"]["replayed"] != 3*rounds+1 or server["stats"]["expired"] < 1:
        raise ValueError("missing replay/expiry evidence")
    command_groups = {}
    for sample in dispatch:
        if (sample["owner_ordinal"],sample["sequence"]) in main_dispatch_keys:
            label=sample["command"]+"/"+sample["code"]
            command_groups.setdefault(label,[]).append(sample)
    controls={label:{"queue_ms":distribution([s["queue_ms"] for s in samples]),
                     "backend_ms":distribution([s["backend_ms"] for s in samples])}
              for label,samples in command_groups.items()}
    return {"admitted_and_removed_contexts":len(admitted), "main_backend_commands":controls, "transport": data["transport"], "rounds": rounds,
            "main_predictions":6*rounds, "recovery_predictions":2,
            "load_wall_ms":data["load_wall_ms"], "main_predicted_tokens_per_second":6*rounds/(data["load_wall_ms"]/1000),
            "clients":reports, "main_token_owner_order":owners,
            "peak_contexts":server["peak_contexts"], "peak_kv_bytes":server["peak_kv_bytes"],
            "final_contexts":server["final_sessions"], "final_kv_bytes":server["final_kv_bytes"],
            "sampled_combined_peak_resident_bytes":data["sampled_combined_peak_resident_bytes"],
            "sampled_combined_peak_private_bytes":data["sampled_combined_peak_private_bytes"],
            "transport_stats":server["transport_stats"],
            "scope":"fixed two-step resets, three users on one physical host; no latency SLA or leak/scaling proof",
            "percentiles":"nearest rank, main Next RPCs only, six samples per user at default rounds",
            "residual_scope":"client RPC minus authenticated queue and backend wall; includes TLS, framing, scheduling, post-dispatch work; not pure transport"}


def read_report(path):
    path=Path(path)
    report=analyze(json.loads(path.read_text(encoding="utf-8-sig")))
    memory=path.with_name("memory-samples.csv" if path.name=="summary.json" else path.stem+"-memory.csv")
    if memory.exists():
        with memory.open(encoding="utf-8-sig",newline="") as source:
            rows=[r for r in csv.DictReader(source) if r["phase"]=="load"]
        gaps=[float(b["elapsed_ms"])-float(a["elapsed_ms"]) for a,b in zip(rows,rows[1:])]
        if any(g<0 for g in gaps): raise ValueError("nonmonotonic sample clock")
        report["memory_sampling"]={"transport":report["transport"],"load_sample_count":len(rows),
                                   "observed_load_sample_gap_ms":distribution(gaps)}
    return report


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: summarize-session-load.py SUMMARY.json [SUMMARY.json ...]")
    print(json.dumps([read_report(p) for p in sys.argv[1:]], indent=2))
