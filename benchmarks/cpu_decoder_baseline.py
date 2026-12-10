"""Run only the synthetic CPU decoder example; no weights, model/network/cloud API."""
import argparse
import ctypes
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import time


def summarize(records, rounds, iterations):
    if not records or records[0].get("schema") != "synthetic-cpu-decoder-v1" or not records[0].get("optimized_build"):
        raise ValueError("release synthetic decoder output required")
    if records[-1] != dict(kind="complete", cases=3, windows=12*rounds, numeric_checks_passed=True):
        raise ValueError("incomplete benchmark")
    cases=[x for x in records if x.get("kind")=="case"]
    samples=[x for x in records if x.get("kind")=="sample"]
    if len(cases)!=3 or {x["label"] for x in cases}!={"small","medium","large"} or len(samples)!=12*rounds:raise ValueError("sample counts")
    if records[0].get("rounds")!=rounds or records[0].get("iterations")!=iterations:
        raise ValueError("environment repetition mismatch")
    result=[]
    for case in cases:
        rows=[x for x in samples if x["label"]==case["label"]]
        if len(rows)!=4*rounds:raise ValueError("case windows")
        indexed={(x["round"],x["slot"]):x for x in rows}
        if len(indexed)!=4*rounds:raise ValueError("duplicate window")
        for round in range(rounds):
            order=["reference","matrix","matrix","reference"] if round%2==0 else ["matrix","reference","reference","matrix"]
            for slot,kernel in enumerate(order):
                r=indexed.get((round,slot),{})
                if r.get("kernel")!=kernel or r.get("iterations")!=iterations:raise ValueError("window order/repetitions")
                if not math.isfinite(r["per_request_ms"]) or r["per_request_ms"]<=0:raise ValueError("invalid latency")
                if len(r.get("per_step_ms",[]))!=4 or any(not math.isfinite(v) or v<=0 for v in r["per_step_ms"]):raise ValueError("invalid step latency")
        stats={}
        for kernel in ["reference","matrix"]:
            values=[x["per_request_ms"] for x in rows if x["kernel"]==kernel]
            stats[kernel]=dict(windows=len(values),median_ms=statistics.median(values),min_ms=min(values),max_ms=max(values))
        result.append(dict(case=case,latency=stats,reference_over_matrix_median_ratio=stats["reference"]["median_ms"]/stats["matrix"]["median_ms"]))
    return result


def windows_memory(process):
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[("cb",wintypes.DWORD),("faults",wintypes.DWORD)]+[(x,ctypes.c_size_t) for x in ["peak_ws","ws","peak_paged","paged","peak_nonpaged","nonpaged","pagefile","peak_pagefile","private"]]
    value=Counters();value.cb=ctypes.sizeof(value)
    function=ctypes.WinDLL("psapi").GetProcessMemoryInfo
    function.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD];function.restype=wintypes.BOOL
    if function(int(process._handle),ctypes.byref(value),value.cb):return value.peak_ws,value.private
    return 0,0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--metadata",type=Path,required=True);parser.add_argument("--rounds",type=int,default=6);parser.add_argument("--iterations",type=int,default=2)
    a=parser.parse_args()
    if not 1<=a.rounds<=20 or not 1<=a.iterations<=20:parser.error("rounds/iterations1..20")
    if a.metadata.stat().st_size>4096:raise ValueError("metadata bound")
    metadata=json.loads(a.metadata.read_text(encoding="utf-8-sig"))
    if set(metadata)!={"cpu_model","ram_bytes","rust_version"} or not isinstance(metadata["cpu_model"],str) or len(metadata["cpu_model"])>256 or type(metadata["ram_bytes"]) is not int or metadata["ram_bytes"]<=0 or not isinstance(metadata["rust_version"],str) or len(metadata["rust_version"])>128:
        raise ValueError("generic cpu_model/ram_bytes/rust_version metadata required")
    binary=a.binary.resolve(strict=True);a.output.mkdir(parents=True,exist_ok=False)
    started=dt.datetime.now(dt.timezone.utc).isoformat();clock=time.monotonic();peak=private=0
    with (a.output/"raw.jsonl").open("w",encoding="utf-8") as stdout,(a.output/"stderr.txt").open("w",encoding="utf-8") as stderr:
        child=subprocess.Popen([str(binary),str(a.rounds),str(a.iterations)],stdout=stdout,stderr=stderr)
        while child.poll() is None:
            if time.monotonic()-clock>300:
                child.kill();child.wait();raise TimeoutError("owned synthetic benchmark exceeded300s")
            if platform.system()=="Windows":
                ws,commit=windows_memory(child);peak=max(peak,ws);private=max(private,commit)
            time.sleep(.1)
        if child.returncode:raise RuntimeError("synthetic benchmark failed; preserve output and stderr")
    records=[json.loads(x) for x in (a.output/"raw.jsonl").read_text().splitlines()]
    root=Path(__file__).resolve().parents[1]
    paths=sorted([*root.glob("crates/mesh-engine/src/**/*.rs"),*root.glob("crates/mesh-model/src/**/*.rs"),*root.glob("crates/mesh-model/examples/support/**/*.rs"),root/"crates/mesh-model/examples/cpu-decoder-bench.rs"])
    source=hashlib.sha256()
    for path in paths:source.update(str(path.relative_to(root)).replace("\\","/").encode()+b"\0"+path.read_text(encoding="utf-8").replace("\r\n","\n").encode())
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    dirty=bool(subprocess.check_output(["git","status","--porcelain"],cwd=root,text=True).strip())
    summary=dict(schema="synthetic-cpu-decoder-report-v1",source_base_revision=revision,source_dirty_at_run=dirty,runtime_source_tree_sha256_lf=source.hexdigest(),started_at_utc=started,os=platform.system(),architecture=platform.machine(),
        metadata=metadata,binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),wall_seconds=time.monotonic()-clock,
        sampled_os_peak_working_set_bytes=peak or None,sampled_private_commit_bytes=private or None,
        memory_sampling_ms=100,memory_scope="Windows child process, sampled OS lifetime peak working set/private commit; not a hard memory cap", 
        affinity_enforced=False,real_model=False,environment=records[0],cases=summarize(records,a.rounds,a.iterations))
    (a.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary))

if __name__=="__main__":main()
