"""Authored controls for a trusted local binary. New output directory only."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import struct
import subprocess
import time

spec=importlib.util.spec_from_file_location('authored_audit',Path(__file__).with_name('check-reuse-audit.py'))
fixture_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture_module)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();binary=args.binary.resolve(strict=True);out=args.output.resolve()
    out.mkdir(exist_ok=False);records=[]
    for label,dtype,unique in [('repeat-f32','F32',False),('unique-f32','F32',True),('repeat-bf16','BF16',False)]:
        root=out/label;fixture_module.fixture(root,dtype,unique,2)
        if unique:
            catalog=json.loads((root/'catalog.json').read_text())
            for expert in range(2):
                path=root/f'expert-{expert}.safetensors';data=bytearray(path.read_bytes())
                start=8+struct.unpack_from('<Q',data)[0]
                for offset in range(start,len(data),4):
                    struct.pack_into('<f',data,offset,struct.unpack_from('<f',data,offset)[0]*1e-6)
                path.write_bytes(data);catalog['experts'][str(expert)]['sha256']=hashlib.sha256(data).hexdigest()
            (root/'catalog.json').write_text(json.dumps(catalog))
        before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
        clock=time.perf_counter()
        run=subprocess.run([str(binary),str(root),'2'],capture_output=True,text=True,timeout=120)
        if run.returncode:
            (out/(label+'-error.txt')).write_text(run.stderr)
            raise RuntimeError('benchmark failed; private diagnostic retained')
        data=json.loads(run.stdout)
        assert data['measured_experts']==2 and data['complete_model_coverage']
        assert data['all_accuracy_checks_passed']
        assert len(data['experts'])==2
        for e in data['experts']:
            assert e['coefficients']==393216 and e['groups']==(393216 if unique else 1280)
            assert len(e['accuracy'])==8 and len(e['windows'])==20
            assert e['accuracy_passed'] and e['co_resident_weight_payload_bytes']==e['dense_payload_bytes']+e['grouped_payload_bytes']
            for r in range(5):
                windows=[w for w in e['windows'] if w['round']==r]
                assert [w['method'] for w in windows]==(['faer','distributive','distributive','faer'] if r%2==0 else ['distributive','faer','faer','distributive'])
                assert all(w['iterations']==16 and w['wall_ms']>0 for w in windows)
        assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
        records.append(dict(case=label,authored=True,wall_seconds=time.perf_counter()-clock,result=data))
    failures=[]
    for bound in [0,17]:
        run=subprocess.run([str(binary),str(out/'repeat-f32'),str(bound)],capture_output=True,text=True,timeout=10)
        assert run.returncode and not run.stdout;failures.append(dict(case=f'expert-bound-{bound}',exit_code=run.returncode))
    path=out/'repeat-f32/expert-0.safetensors';data=bytearray(path.read_bytes());data[-1]^=1;path.write_bytes(data)
    run=subprocess.run([str(binary),str(out/'repeat-f32'),'1'],capture_output=True,text=True,timeout=10)
    assert run.returncode and not run.stdout and 'SHA256' in run.stderr
    failures.append(dict(case='checksum',exit_code=run.returncode))
    report=dict(schema='mesh-authored-distributive-validation-v1',os=platform.system().lower(),pretrained_weights=False,
        cases=records,expected_failures=failures,binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=True,cases=3,expert_cases=6,windows=120,expected_failures=3)))


if __name__=='__main__':main()
