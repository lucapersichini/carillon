#!/usr/bin/env python3
"""Opt-in fixed-trace real MoE on three local processes. No download/provisioning."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'cloud-pilot'))
from weights import build

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def endpoint():
    with socket.socket() as s:s.bind(('127.0.0.1',0));return '127.0.0.1:'+str(s.getsockname()[1])
def spawn(argv,stdout,stderr):
    return subprocess.Popen([str(a) for a in argv],stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
def stop(process):
    if process.poll() is None:
        process.terminate()
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
def wait_file(process,path,predicate,timeout):
    until=time.monotonic()+timeout
    while time.monotonic()<until:
        if path.exists() and predicate(path.read_text(encoding='utf-8',errors='replace')):return
        if process.poll() is not None:raise RuntimeError('Owned process exited before expected readiness; inspect private logs')
        time.sleep(.05)
    raise RuntimeError('Bounded readiness deadline; inspect private logs')
def hardware():
    result={'os':platform.platform(),'architecture':platform.machine(),'cpu':platform.processor(),'ram_bytes':None,'storage_type':'unmeasured','network':'local loopback; no physical LAN/cloud claim'}
    if os.name=='nt':
        r=subprocess.run(['powershell.exe','-NoProfile','-Command',"@{cpu=(Get-CimInstance Win32_Processor).Name;ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory}|ConvertTo-Json -Compress"],capture_output=True,text=True,timeout=20,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        result.update(json.loads(r.stdout))
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True);ap.add_argument('--catalog',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--binary-dir',type=Path,default=REPO/'target/release')
    ap.add_argument('--transports',default='tls,persistent,quic');ap.add_argument('--order',default='parallel,serial,serial,parallel')
    ap.add_argument('--admission-only',action='store_true',help='only reject duplicate pins and swapped shard inventories')
    args=ap.parse_args();modes=args.transports.split(',');order=args.order.split(',')
    if not 1<=len(modes)<=3 or len(set(modes))!=len(modes) or any(m not in ('tls','persistent','quic') for m in modes):ap.error('select unique tls,persistent,quic transports')
    if not 1<=len(order)<=4 or any(m not in ('serial','parallel') for m in order):ap.error('order requires 1..4 serial/parallel entries')
    out=args.output.resolve();private=(REPO/'.local-lab').resolve()
    if not out.is_relative_to(private) or out==private:ap.error('output must be a new ignored .local-lab subdirectory')
    out.mkdir(parents=True,exist_ok=False)
    manifest=build(args.source,args.catalog);write(out/'verified-weights.json',manifest)
    stores={name:out/name for name in ('coordinator','worker-0','worker-2')}
    for record in manifest['files']:
        if record['group']=='coordinator':destinations=[stores['coordinator']]
        elif record['name'].startswith('catalog/expert-'):
            flat=int(Path(record['name']).stem.split('-')[-1]);destinations=[stores['worker-'+str(flat%4)]]
        else:destinations=[stores['worker-0'],stores['worker-2']]
        for destination in destinations:
            target=destination/record['name'];target.parent.mkdir(parents=True,exist_ok=True);target.hardlink_to(Path(record['source']).resolve())
    # No full expert store on any execution role. Hardlinks share physical host storage.
    assert all(int(p.stem.split('-')[-1])%4==shard for shard in (0,2) for p in (stores['worker-'+str(shard)]/'catalog').glob('expert-*.safetensors'))
    assert all(int(p.stem.split('-')[-1])%2==1 for p in (stores['coordinator']/'generation').glob('layer-*-expert-*.safetensors'))
    ext='.exe' if os.name=='nt' else '';binary=(args.binary_dir/('examples/multi-model-peer'+ext)).resolve();peer=(args.binary_dir/('mesh-peer'+ext)).resolve()
    for name in stores:subprocess.run([str(peer),'init-identity',str(out/('identity-'+name))],capture_output=True,text=True,check=True,timeout=20)
    oracle=json.loads((args.source/'generation.json').read_text(encoding='utf-8-sig'))
    counts=[]
    for step in oracle['steps']:
        c=[0,0,0]
        for layer in step['layers']:
            for route in layer['routes']:
                i=route['expert'];c[0 if i%2 else (1 if i%4==0 else 2)]+=1
        counts.append(c)
    expected=[a+2*b for a,b in zip(*counts)]
    summary={'schema':'real-multi-provider-lab-v1','started_at':dt.datetime.now(dt.timezone.utc).isoformat(),'hardware':hardware(),
        'binary_sha256':digest(binary),'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        'source_hashes':{str(p.relative_to(REPO)):digest(p) for p in [REPO/'apps/mesh-peer/examples/multi-model-peer.rs',REPO/'apps/mesh-peer/examples/multi_support/dispatch.rs',REPO/'apps/mesh-peer/examples/multi_support/remote.rs',REPO/'crates/mesh-model/examples/compare-generation.rs']},
        'model':manifest['model'],'revision':manifest['revision'],'expected_lane_calls_including_replay':expected,
        'scope':'three processes on one host, hardlinked disjoint selected files, two-step real trace plus deliberate rejected append; not independent-machine capacity or general chat',
        'samples':[],'faults':[],'admissions':[],'admission_only':args.admission_only,'cleanup_verified':False}
    def trial(mode,dispatch,label,fault=False,admission=None):
        directory=out/label;directory.mkdir();processes=[];streams=[];addresses=[endpoint(),endpoint()]
        while addresses[0]==addresses[1]:addresses[1]=endpoint()
        workers=[{'shard':shard,'address':address,'trust_cert':str(out/('identity-worker-'+str(shard))/'cert.der')} for shard,address in zip((0,2),addresses)]
        configured=[dict(w) for w in workers]
        if admission=='duplicate-pins':configured[1]['trust_cert']=configured[0]['trust_cert']
        if admission=='swapped-inventories':
            configured[0]['address'],configured[1]['address']=configured[1]['address'],configured[0]['address']
            configured[0]['trust_cert'],configured[1]['trust_cert']=configured[1]['trust_cert'],configured[0]['trust_cert']
        config=directory/'workers.json';write(config,{'format':'mesh-multi-provider-v1','transport':mode,'workers':configured})
        try:
            for w in workers:
                log=directory/('worker-'+str(w['shard'])+'.out');err=log.with_suffix('.err');so=log.open('w');se=err.open('w');streams.extend([so,se])
                process=spawn([binary,'serve',stores['worker-'+str(w['shard'])]/'catalog',out/('identity-worker-'+str(w['shard'])),out/'identity-coordinator/cert.der',w['address'],mode,str(w['shard'])],so,se);processes.append(process)
                wait_file(process,log,lambda s:'"ready":true' in s,30)
            raw=directory/'check.json';err=directory/'check.err';so=raw.open('w');se=err.open('w');streams.extend([so,se])
            start=time.monotonic();client=spawn([binary,'check',stores['coordinator']/'generation',stores['coordinator']/'catalog',out/'identity-coordinator',config,dispatch],so,se);processes.append(client)
            if admission:
                client.wait(timeout=30)
                expected_error='distinct pinned identities' if admission=='duplicate-pins' else 'remote model/shard inventory mismatch'
                if client.returncode==0 or raw.read_text().strip() or expected_error not in err.read_text():raise RuntimeError('Invalid admission did not fail at the expected guard')
                return {'transport':mode,'case':admission,'rejected':True,'wall_ms':(time.monotonic()-start)*1000,'exit_code':client.returncode}
            if fault:
                wait_file(client,err,lambda s:'GROUP_DISPATCH_STARTED' in s,120)
                failure_start=time.monotonic();stop(processes[0]);client.wait(timeout=45)
                if client.returncode==0 or raw.read_text().strip():raise RuntimeError('Lost shard unexpectedly produced successful inference')
                return {'transport':mode,'case':'worker-0-loss-after-admission-at-first-group','expected_failure':True,'failure_wall_ms':(time.monotonic()-failure_start)*1000,'exit_code':client.returncode}
            client.wait(timeout=300)
            if client.returncode:raise RuntimeError('Native multi-provider check failed; inspect retained private stderr')
            native=json.loads(raw.read_text());g=native['groups'];r=native['report']
            if r['generated_ids']!=[510,806,2181] or g['groups']!=48 or g['lane_calls']!=expected or [w['calls'] for w in native['workers']]!=expected[1:] or (dispatch=='parallel' and not g['three_lane_groups']):raise RuntimeError('Incomplete native three-lane trajectory')
            return {'transport':mode,'dispatch':dispatch,'label':label,'process_wall_ms':(time.monotonic()-start)*1000,'native':native}
        finally:
            for process in reversed(processes):stop(process)
            for stream in streams:stream.close()
            if any(p.poll() is None for p in processes):raise RuntimeError('Owned process cleanup incomplete')
    try:
        for mode in modes:
            for bad in ('duplicate-pins','swapped-inventories'):
                summary['admissions'].append(trial(mode,'parallel',mode+'-admission-'+bad,admission=bad));write(out/'summary.json',summary)
            if args.admission_only:continue
            for index,dispatch in enumerate(order):
                label=f'{mode}-{index}-{dispatch}';sample=trial(mode,dispatch,label);summary['samples'].append(sample);write(out/'summary.json',summary);print(json.dumps({'completed':label,'wall_ms':sample['native']['wall_ms']}),flush=True)
            summary['faults'].append(trial(mode,'parallel',mode+'-fault',True));write(out/'summary.json',summary)
            sample=trial(mode,'parallel',mode+'-recovery');summary['samples'].append(sample);write(out/'summary.json',summary);print(json.dumps({'completed':mode+'-recovery','wall_ms':sample['native']['wall_ms']}),flush=True)
        summary['status']='passed';summary['cleanup_verified']=True
    except Exception:
        summary['status']='failed';write(out/'summary.json',summary);raise
    write(out/'summary.json',summary);print(json.dumps({'status':'passed','samples':len(summary['samples']),'faults':len(summary['faults']),'cleanup_verified':True}),flush=True)
if __name__=='__main__':main()
