"""Validate saved private-guest fixed trajectories; no model/network/admin needed."""
import json
import math
import statistics
import sys
from pathlib import Path


def analyze(data):
    if data["schema"] != "private-guest-session-load-v1" or data["rounds"] != 1:
        raise ValueError("unsupported guest trial")
    server = data["server"]
    if len(data["clients"]) != 3 or len(server["events"]) != 10:
        raise ValueError("missing real predictions")
    if (server["final_sessions"] or server["final_kv_bytes"] or
            server["peak_contexts"] != 3 or server["peak_kv_bytes"] > 2*1024*1024 or
            server["failed_steps"] != 1 or not server["parallel_groups"] or not server["private_lab"]):
        raise ValueError("resource/failure/scope mismatch")
    stats = server["stats"]
    for name in ("untrusted", "abandoned", "probe", "worker_loss"):
        if data[name]["status"] != "passed":
            raise ValueError("missing executed control/fault check")
    if (stats["replayed"] != 5 or stats["expired"] < 1 or stats["tls_failures"] < 1 or
            server["remote_calls"] != 576):
        raise ValueError("missing control or remote evidence")
    dispatch = server["dispatch"]
    keys = {(s["owner_ordinal"], s["sequence"]): s for s in dispatch}
    if len(keys) != len(dispatch) or len(dispatch) != stats["processed"] or len(dispatch) > 256:
        raise ValueError("duplicate/unbounded backend dispatch")
    live, admitted = set(), set()
    for event in server["lifecycle"]:
        ordinal = event["session_ordinal"]
        if event["action"] == "admitted":
            if ordinal in admitted:
                raise ValueError("reused context")
            admitted.add(ordinal)
            live.add(ordinal)
        elif event["action"] == "removed" and ordinal in live:
            live.remove(ordinal)
        else:
            raise ValueError("unbalanced lifecycle")
        if event["contexts"] != len(live) or event["kv_bytes"] != len(live)*524288:
            raise ValueError("K/V lifecycle mismatch")
    if live or len(admitted) != 7:
        raise ValueError("missing cleanup/admission")
    clients = data["clients"] + [data["recovery"], data["restarted"]]
    owners, prediction_count = [], 0
    for client in clients:
        opened = [s for s in dispatch if s["sequence"] == client["sequence_base"] and s["code"] == "Opened"]
        if len(opened) != 1 or len(client["predictions"]) != 2:
            raise ValueError("missing client trajectory")
        if [p["position"] for p in client["predictions"]] != [0, 1]:
            raise ValueError("missing autoregressive feedback position")
        owner = opened[0]["owner_ordinal"]
        owners.append(owner)
        for prediction in client["predictions"]:
            sample = keys[(owner, prediction["sequence"])]
            position = prediction["position"]
            if (position not in (0, 1) or prediction["next_token_id"] != (806, 2181)[position] or
                    sample["code"] != "Token" or sample["position"] != position+1):
                raise ValueError("client/backend mismatch")
            prediction_count += 1
    if len(set(owners[:3])) != 3 or owners[3] != owners[1] or owners[4] != owners[0]:
        raise ValueError("owner reuse/isolation mismatch")
    completed = {}
    for event in server["events"]:
        position = event["position"]
        if position not in (0, 1) or event["next_token_id"] != (806, 2181)[position]:
            raise ValueError("native event trajectory mismatch")
        completed.setdefault(event["session_ordinal"], []).append(position)
        if event["group_dispatch"]["groups"] != 16 or event["group_dispatch"]["parallel_groups"] <= 0:
            raise ValueError("parallel expert path missing")
        # The running native example validates every element with the fixed oracle.
        # Saved evidence must retain the full comparison cardinality/tolerances.
        check = event["comparison"]
        if check["logits"]["values"] != 50304 or check["hidden"]["values"] != 2048:
            raise ValueError("missing full oracle comparison")
        if (check["logits"]["absolute_tolerance"] != 1e-4 or
                check["logits"]["relative_tolerance"] != 2e-4):
            raise ValueError("oracle tolerance changed")
    if (len(completed) != 5 or any(positions != [0, 1] for positions in completed.values()) or
            sum(e["remote_calls"] for e in server["events"]) != 575):
        raise ValueError("missing complete successful remote trajectories")
    queues = [s["queue_ms"] for s in dispatch]
    if not queues or any(not math.isfinite(v) or v < 0 for v in queues):
        raise ValueError("invalid timing")
    return {"transport": data["transport"], "predictions": prediction_count,
            "verified_logits": prediction_count*50304, "verified_hidden": prediction_count*2048,
            "load_wall_ms": data["load_wall_ms"], "guest_wall_ms": data["guest_wall_ms"],
            "max_backend_queue_ms": max(queues), "mean_backend_queue_ms": statistics.mean(queues),
            "admitted_removed_contexts": len(admitted), "final_contexts": 0, "final_kv_bytes": 0,
            "remote_attempts": server["remote_calls"], "transport_stats": server["transport_stats"],
            "sampled_coordinator_peak_resident_bytes": data["sampled_coordinator_peak_resident_bytes"],
            "scope": "two Windows guests sharing one physical host, fixed two-step resets; not physical LAN or capacity scaling"}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: summarize-guest-sessions.py SUMMARY.json [SUMMARY.json ...]")
    print(json.dumps([analyze(json.loads(Path(p).read_text(encoding="utf-8-sig")))
                      for p in sys.argv[1:]], indent=2))
