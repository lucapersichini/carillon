"""Validate fixed-trace shared-session evidence and export numerical allowlists only.

No model execution, cloud calls, credentials or host identifiers are required.
"""
import argparse
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            "invalid finite nonnegative measurement")
    return value


def fields(value, names):
    return {key: number(value[key]) for key in names.split()}


def service(raw, count, contexts, failures, parallel=True):
    require(raw["schema"] == "session-service-check-v1", "unsupported service evidence")
    require(raw["final_sessions"] == raw["final_kv_bytes"] == 0, "context/KV leak")
    require(raw["peak_contexts"] == contexts and raw["peak_kv_bytes"] <= (1 if contexts == 2 else 2)*1024**2,
            "context/KV capacity exceeded")
    require(raw["failed_steps"] == failures, "missing fault coverage")
    require(raw["stats"]["replayed"] == (2 if contexts == 2 else 5), "missing replay rejection")
    require(raw["stats"]["expired"] >= 1 and raw["stats"]["tls_failures"] >= 1,
            "missing lease/authentication coverage")
    require(len(raw["events"]) == count and len(raw["multi_workers"]) == 2,
            "missing accepted steps/providers")
    cache = fields(raw["cache"], "hits misses evictions resident_bytes peak_resident_bytes budget_bytes")
    require(24*1024**2 <= cache["budget_bytes"] <= 2016*1024**2,
            "decoded budget outside declared range")
    require(cache["resident_bytes"] <= cache["peak_resident_bytes"] <= cache["budget_bytes"],
            "decoded payload budget exceeded")
    events = []
    owners = {}
    for event in raw["events"]:
        position = event["position"]
        require(type(position) is int and position in (0, 1), "unexpected trace position")
        require(event["next_token_id"] == (806, 2181)[position], "greedy mismatch")
        owner = number(event["session_ordinal"])
        owners.setdefault(owner, []).append(position)
        require(event["comparison"]["hidden"]["values"] == 2048 and
                event["comparison"]["logits"]["values"] == 50304, "incomplete oracle")
        group = event["group_dispatch"]
        require(group["groups"] == 16 and
                ((group["parallel_groups"] > 0 and group["three_lane_groups"] > 0) if parallel else
                 (group["parallel_groups"] == group["three_lane_groups"] == 0)),
                "three-lane dispatch mode not exercised")
        require(len(group["lane_calls"]) == len(group["lane_ms"]) == 3 and
                group["max_lanes"] == 3 and group["max_helper_threads"] == 2,
                "unbounded or missing lane evidence")
        row = fields(event, "session_ordinal position next_token_id wall_ms provider_prepare_ms expert_execution_ms remote_calls remote_invocation_ms cache_hits cache_misses cache_evictions")
        row["group_dispatch"] = fields(group, "groups parallel_groups three_lane_groups dispatch_wall_ms max_lanes max_helper_threads")
        row["group_dispatch"].update({key: [number(n) for n in group[key]] for key in ("lane_calls", "lane_ms")})
        row["hidden_max_abs_error"] = number(event["comparison"]["hidden"]["max_abs_error"])
        row["logits"] = fields(event["comparison"]["logits"], "values max_abs_error absolute_tolerance relative_tolerance original_component_tolerance_violations")
        require(row["logits"]["absolute_tolerance"] == 1e-4 and row["logits"]["relative_tolerance"] == 2e-4,
                "oracle tolerances changed")
        events.append(row)
    require(all(positions == [0, 1] for positions in owners.values()), "owner trace isolation mismatch")
    workers = [fields(w, "shard calls invocation_ms") for w in raw["multi_workers"]]
    for safe, original in zip(workers,raw["multi_workers"]):
        if original.get("transport_stats") is not None:
            stats = fields(original["transport_stats"], "connections requests reused_requests failures setup_us")
            if original["transport_stats"].get("tcp_connect_us") is not None:
                stats["tcp_connect_us"] = number(original["transport_stats"]["tcp_connect_us"])
            require(stats["requests"] == safe["calls"] + 1, "extra/replayed expert transport request")
            safe["transport_stats"] = stats
    require([w["shard"] for w in workers] == [0, 2] and all(w["calls"] > 0 for w in workers), "providers missing")
    require(sum(w["calls"] for w in workers) == raw["remote_calls"], "provider call accounting mismatch")
    require(raw["remote_calls"] > sum(e["remote_calls"] for e in events), "fault made no remote attempt")
    dispatch = []
    for d in raw["dispatch"]:
        require(d["command"].split('(')[0] in ("Open", "Next", "Status", "Cancel"), "invalid command metadata")
        require(d["code"] in ("Opened", "Token", "State", "Cancelled", "NotOpen", "WrongPosition", "Denied", "Busy", "Fault"), "invalid outcome metadata")
        dispatch.append(fields(d, "owner_ordinal sequence position queue_ms backend_ms") | {"command": d["command"].split('(')[0], "code": d["code"]})
    return fields(raw, "remote_calls failed_steps peak_contexts peak_kv_bytes final_sessions final_kv_bytes dense_admission_bytes model_initialization_ms") | {
        "cache": cache, "events": events, "workers": workers, "dispatch": dispatch,
        "stats": fields(raw["stats"], "accepted rejected tls_failures busy processed replayed expired abandoned max_queue_wait_ms")}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def host(path):
    raw = read(path)
    require(raw["two_providers"] and type(raw["parallel_experts"]) is bool, "wrong host profile")
    require(raw["expert_transport"] == "persistent", "cache comparison requires persistent TLS")
    require(len(raw["clients"]) == 2 and len(raw["worker_failure_checks"]) == 2, "incomplete host clients/faults")
    require(raw["capacity"]["status"] == "passed", "missing capacity refusal")
    for client in raw["clients"]:
        require(client["status"] == "passed" and client["predictions"] == 2 and client["cancelled"] and client["replay_rejected"] and client["wrong_position_rejected"], "client checks incomplete")
    return fields(raw, "local_cache_mib worker_cache_mib generation_wall_ms sampled_combined_peak_working_set_bytes resident_sample_interval_ms idle_wait_ms") | {
        "transport": "persistent", "dispatch_mode": "parallel" if raw["parallel_experts"] else "serial",
        "server": service(raw["server"], 4, 2, 2, raw["parallel_experts"]),
        "failure_wall_ms": [number(f["wall_ms"]) for f in raw["worker_failure_checks"]]}


def guests(path):
    root = Path(path)
    campaign = read(root / "report.json")
    require(campaign["schema"] == "private-multi-guest-campaign-v1" and campaign["status"] == "passed", "guest campaign incomplete")
    require(campaign["final_vm_states"] == ["Off", "Off"] and len(campaign["cleanup"]) == 2 and
            all(c["result"]["remaining_rules"] == 0 for c in campaign["cleanup"]), "guest cleanup incomplete")
    require(not campaign["physical_lan"] and not campaign["xdp"], "unexpected guest topology/driver scope")
    trials = []
    require(len(campaign["trials"]) == 6, "six direction/transport pairs required")
    for direction in (0, 1):
        for transport in ("tls", "persistent", "quic"):
            saved = [t for t in campaign["trials"] if t["coordinator"] == direction and t["transport"] == transport]
            require(len(saved) == 1 and saved[0]["state"] == "passed" and saved[0]["worker_stop_verified"] and saved[0]["restarted_worker"], "missing provider loss/restart")
            raw = read(root / f"direction-{direction}-{transport}" / "summary.json")
            require(raw["transport"] == transport and raw["worker_loss"]["status"] == "passed", "transport/fault mismatch")
            for key in ("recovery", "restarted"):
                require(raw[key]["status"] == "passed", "fresh-context recovery failed")
            trials.append({"direction": direction, "transport": transport,
                           **fields(raw, "load_wall_ms guest_wall_ms sample_count sampled_coordinator_peak_resident_bytes sampled_coordinator_peak_private_bytes"),
                           "worker_peak_resident_bytes": number(saved[0]["worker_peak_resident_bytes"]),
                           "failure_wall_ms": number(raw["worker_loss"]["wall_ms"]),
                           "initial_worker_startup_ms": number(saved[0]["initial_worker"]["startup_ms"]),
                           "restarted_worker_startup_ms": number(saved[0]["restarted_worker"]["startup_ms"]),
                           "server": service(raw["server"], 10, 3, 1)})
    return {"trials": trials, "final_vms_off": True, "temporary_rules_remaining": 0,
            "setup_and_campaign_ms": number(campaign["elapsed_ms"]),
            "stages": [{"guest": number(s["guest"]), "stage": s["stage"] if s["stage"] in ("boot-and-session", "deployment-and-integrity") else "unknown", "ms": number(s["ms"]), **({"integrity": fields(s["proof"], "verified_files expert_files bytes") | ({"reused_files":number(s["proof"]["reused_files"])} if "reused_files" in s["proof"] else {})} if "proof" in s else {})} for s in campaign["stages"]]}


def failed_guests(path):
    root = Path(path)
    raw = read(root / "report.json")
    require(raw["status"] == "failed" and raw["final_vm_states"] == ["Off", "Off"], "unsuccessful campaign/cleanup missing")
    require(len(raw["cleanup"]) == 2 and all(c["result"]["remaining_rules"] == 0 for c in raw["cleanup"]), "unsuccessful cleanup missing")
    failed = [t for t in raw["trials"] if t["coordinator"] == 0 and t["transport"] == "persistent" and t["state"] == "failed"]
    require(len(failed) == 1, "expected retained persistent trial missing")
    trial = root / "direction-0-persistent"
    require("10060" in (trial / "server.stderr").read_text(encoding="utf-8-sig"), "expected timeout evidence missing")
    predictions = 0
    for name in ("a","b","c"):
        lines = (trial / f"client-{name}.stdout").read_text(encoding="utf-8-sig").splitlines()
        client = json.loads("\n".join(lines[1:]))
        require(client["status"] == "passed" and [p["next_token_id"] for p in client["predictions"]] == [806,2181], "unsuccessful trial main trajectory incomplete")
        predictions += len(client["predictions"])
    passed = read(root / "direction-0-tls" / "summary.json")
    return {"transport":"persistent", "direction":0, "phase":"new-context recovery before planned worker kill",
            "windows_socket_error":10060, "main_predictions_checked":predictions,
            "failed_trial_host_wall_ms":number(failed[0]["host_wall_ms"]),
            "full_initial_setup_campaign_cleanup_ms":number(raw["elapsed_ms"]),
            "final_vms_off":True,"temporary_rules_remaining":0,
            "initial_tls_passed": {"load_wall_ms":number(passed["load_wall_ms"]),
                                   "failure_wall_ms":number(passed["worker_loss"]["wall_ms"]),
                                   "server":service(passed["server"],10,3,1)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", action="append", default=[])
    parser.add_argument("--guests")
    parser.add_argument("--failed-guests")
    parser.add_argument("--final-host", action="append", default=[])
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checks")
    parser.add_argument("--harness-commit")
    parser.add_argument("--session-sha256")
    parser.add_argument("--worker-sha256")
    args = parser.parse_args()
    require(len(args.source_commit) == 40 and all(c in "0123456789abcdef" for c in args.source_commit), "invalid source commit")
    output = {"schema": "shared-multi-provider-evidence-v1", "date": "2026-10-26", "native_source_commit": args.source_commit,
              "hardware": {"host_os": "Windows 11 build 26300", "cpu": "Intel Core i7-1355U", "host_ram_bytes": 34029125632,
                           "guest_count": 2, "guest_ram_bytes_each": 4294967296, "guest_vcpus_each": 2,
                           "rust": "1.98.1", "storage_type": "NVMe-backed host filesystem; guests use differencing VHDX; physical I/O not isolated"},
              "model": {"repository": "allenai/OLMoE-1B-7B-0924", "revision": "6d84c48581ece794365f2b8e9cfb043c68ade9c5", "execution": "F32 from BF16 fixed selected trace", "tokens": [510, 806, 2181]},
              "host_samples_exploratory_pre_final_build": [host(p) for p in args.host],
              "final_host_regressions": [host(p) for p in args.final_host],
              "physical_lan": False, "cloud_resources_created": False, "xdp": False}
    if args.guests:
        require(all(h and len(h)==64 and all(c in "0123456789abcdefABCDEF" for c in h) for h in (args.session_sha256,args.worker_sha256)), "guest binary hashes required")
        output["guest_binary_sha256"] = {"session_service":args.session_sha256.lower(),"multi_model_peer":args.worker_sha256.lower()}
        output["guests"] = guests(args.guests)
    if args.failed_guests:
        output["retained_unsuccessful_guest_trial"] = failed_guests(args.failed_guests)
    if args.checks:
        checks=read(args.checks)
        expected={"fmt","build","test","clippy","multi-test","session-test","adapter-clippy"}
        require(len(checks)==7 and {c["check"] for c in checks}==expected and all(c["exit"]==0 for c in checks), "code validation incomplete")
        output["executed_windows_checks"]=[{"check":c["check"],**fields(c,"seconds exit")} for c in checks]
    if args.harness_commit:
        require(len(args.harness_commit)==40 and all(c in "0123456789abcdef" for c in args.harness_commit), "invalid harness commit")
        output["guest_harness_source_commit"]=args.harness_commit
    output["completed_campaign_predictions"]=sum(len(s["server"]["events"]) for s in output["host_samples_exploratory_pre_final_build"]+output["final_host_regressions"])+sum(len(t["server"]["events"]) for t in output.get("guests",{}).get("trials",[]))
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
