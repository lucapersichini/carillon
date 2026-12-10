"""Two real-weight processes with complementary files, explicit mTLS and oracle checks."""
import argparse,json,shutil,subprocess,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--oracle-directory',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();source=a.oracle_directory.resolve();out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    oracle=json.loads((source/'oracle.json').read_text())
    catalog=dict(format='mesh-gated-catalog-v1',model=oracle['model'],revision=oracle['revision'],
        normalization='full-softmax',input_size=2048,hidden_size=1024,total_experts=64,top_k=8,
        router=oracle['router'],experts=oracle['experts'])
    binary=Path('target/release/examples/real-peer.exe').resolve()
    init=Path('target/release/mesh-peer.exe').resolve()
    roots=[]
    for parity in range(2):
        root=out/('even' if parity==0 else 'odd');root.mkdir();roots.append(root)
        (root/'catalog.json').write_text(json.dumps(catalog,sort_keys=True,indent=2))
        shutil.copyfile(source/'router.safetensors',root/'router.safetensors')
        shutil.copyfile(source/'oracle.json',root/'oracle.json')
        for name in oracle['experts']:
            if int(name)%2==parity:shutil.copyfile(source/f'expert-{name}.safetensors',root/f'expert-{name}.safetensors')
        subprocess.run([str(init),'init-identity',str(root/'identity')],check=True,capture_output=True,timeout=15)
    reports=[]
    for server_index in (0,1):
        server=roots[server_index];client=roots[1-server_index]
        server_name='even' if server_index==0 else 'odd';client_name='odd' if server_index==0 else 'even'
        stderr=(out/f'{server_name}-server.stderr').open('w')
        process=subprocess.Popen([str(binary),str(server),str(server/'identity'),str(client/'identity/cert.der'),
            'serve','127.0.0.1:0',server_name],stdout=subprocess.PIPE,stderr=stderr,text=True)
        try:
            # Bounded readiness reader; no probe consumes the single TLS session.
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                pending=pool.submit(process.stdout.readline)
                try:ready=json.loads(pending.result(timeout=15))
                except Exception:
                    process.kill();raise
            start=time.perf_counter()
            run=subprocess.run([str(binary),str(client),str(client/'identity'),str(server/'identity/cert.der'),
                'check',ready['address'],client_name],capture_output=True,text=True,timeout=30)
            elapsed=time.perf_counter()-start
            (out/f'{server_name}-client.stdout').write_text(run.stdout)
            (out/f'{server_name}-client.stderr').write_text(run.stderr)
            if run.returncode:raise ValueError(run.stderr)
            process.wait(timeout=10)
            if process.returncode:raise ValueError('server failed')
            result=json.loads(run.stdout)
            if result['status']!='passed' or len(result['samples'])!=2:raise ValueError('incomplete verification')
            reports.append(dict(server=server_name,client=client_name,process_seconds=elapsed,result=result))
        finally:
            if process.poll() is None:process.kill();process.wait()
            stderr.close()
    (out/'summary.json').write_text(json.dumps(dict(scope='two localhost processes, complementary actual weight files, mTLS persistent v2',reports=reports),indent=2))
    print(json.dumps(reports,indent=2))
if __name__=='__main__':main()
