"""Rotate streaming/96MiB/336MiB decoded-cache trials on existing real weights."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-directory",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True,help="new evidence directory")
    parser.add_argument("--binary",type=Path,default=Path("target/release/examples/compare-sparse-block.exe"))
    args=parser.parse_args()
    binary=args.binary.resolve()
    if not binary.is_file():
        raise ValueError("build the release comparison example first")
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    variants=[("stream",0),("cache96",96),("cache336",336)]
    for trial in range(3):
        order=variants[trial:]+variants[:trial]
        for name,mib in order:
            command=[str(binary),str(args.oracle_directory.resolve()),"--cache-mib",str(mib),"--repeats","4"]
            start=time.perf_counter()
            run=subprocess.run(command,capture_output=True,text=True,timeout=60)
            elapsed=time.perf_counter()-start
            stem=f"trial-{trial}-{name}"
            (out/(stem+".json")).write_text(run.stdout)
            (out/(stem+".stderr")).write_text(run.stderr)
            if run.returncode:
                raise ValueError(f"{stem} failed: {run.stderr}")
            result=json.loads(run.stdout)
            if result["status"]!="passed" or len(result["samples"])!=8:
                raise ValueError("incomplete validated trace")
            for sample in result["samples"]:
                metrics=sample["cache"]
                if metrics and metrics["peak_resident_bytes"]>mib*1024*1024:
                    raise ValueError("cache payload budget exceeded")
                if name=="cache336" and sample["repeat"]>0:
                    if any(not call["cache_hit"] or call["source_bytes"] for call in sample["calls"]):
                        raise ValueError("expected warm decoded cache was not resident")
            records.append(dict(trial=trial,variant=name,cache_mib=mib,process_seconds=elapsed,
                                result_file=stem+".json",metrics=result["cache"],
                                sample_wall_ms=[s["wall_ms"] for s in result["samples"]],
                                warm_portion_wall_ms=[s["wall_ms"] for s in result["samples"] if s["repeat"]>0],
                                verified_output_elements=sum(s["output_elements"] for s in result["samples"])))
            (out/"progress.json").write_text(json.dumps(records,indent=2))
            print(f"{stem}: {elapsed:.3f}s, cache={result['cache']}",flush=True)
    summaries={}
    for name,_ in variants:
        subset=[r for r in records if r["variant"]==name]
        summaries[name]=dict(sample_count=sum(len(r["sample_wall_ms"]) for r in subset),
                            mean_ms=statistics.mean(v for r in subset for v in r["sample_wall_ms"]),
                            repeated_portion_mean_ms=statistics.mean(v for r in subset for v in r["warm_portion_wall_ms"]))
    report=dict(scope="two artificial inputs repeated four times, three rotated fresh-process trials",
                records=records,summaries=summaries,
                verified_output_elements=sum(r["verified_output_elements"] for r in records))
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(summaries,indent=2))


if __name__=="__main__":
    main()
