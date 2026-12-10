"""Pinned full-vocabulary head on truncated two-layer states, not generation."""
import argparse
import json
from pathlib import Path
import shutil
import struct
import time
from olmoe_range_common import MODEL, REVISION, digest, fetch_artifact


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    started=time.perf_counter()
    source=json.loads((args.source/'stack.json').read_text())
    if source['model']!=MODEL or source['revision']!=REVISION or source['source_license']!='Apache-2.0':
        raise ValueError('pinned upstream mismatch')
    if len(source['tokens'])!=3 or len(source['layers'])!=2:
        raise ValueError('expected bounded truncated stack')
    if shutil.disk_usage(args.output.parent).free<2*1024**3:
        raise ValueError('need 2GiB free')
    out=args.output.resolve();out.mkdir(exist_ok=False)
    records=[];shard='model-00003-of-00003.safetensors'
    prefix=fetch_artifact(out,records,shard,'prefix.bin',0,8)
    size=struct.unpack('<Q',prefix)[0]
    if not 2<=size<=1024**2: raise ValueError('header bound')
    header=json.loads(fetch_artifact(out,records,shard,'header.json',8,size))
    def tensor(name,shape):
        v=header[name];a,b=v['data_offsets']
        count=1
        for n in shape: count*=n
        if v['dtype']!='BF16' or v['shape']!=shape or b-a!=count*2:
            raise ValueError('unexpected pinned layout')
        if sum(r['bytes'] for r in records)+b-a>224*1024**2:
            raise ValueError('224MiB new-download cap')
        pieces=[]
        for offset in range(a,b,16*1024**2):
            pieces.append(fetch_artifact(out,records,shard,f'{name}-{offset-a}.bin',
                8+size+offset,min(16*1024**2,b-offset)))
        return b''.join(pieces)
    norm=tensor('model.norm.weight',[2048])
    weight=tensor('lm_head.weight',[50304,2048])
    views={'model.norm.weight':dict(dtype='BF16',shape=[2048],data_offsets=[0,len(norm)]),
        'lm_head.weight':dict(dtype='BF16',shape=[50304,2048],data_offsets=[len(norm),len(norm)+len(weight)])}
    encoded=json.dumps(views,separators=(',',':')).encode();encoded+=b' '*(-len(encoded)%8)
    bundle=struct.pack('<Q',len(encoded))+encoded+norm+weight
    (out/'output.safetensors').write_bytes(bundle)
    desc=dict(file='output.safetensors',sha256=digest(bundle),bytes=len(bundle),
        names=['model.norm.weight','lm_head.weight'])
    w=torch.frombuffer(bytearray(weight),dtype=torch.bfloat16).reshape(50304,2048).float()
    n=torch.frombuffer(bytearray(norm),dtype=torch.bfloat16).float()
    x=torch.tensor(source['output']).reshape(3,2048)
    before=time.perf_counter()
    normalized=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*n
    logits=F.linear(normalized,w)
    reference_seconds=time.perf_counter()-before
    result=dict(schema='truncated-head-v1',model=MODEL,revision=REVISION,source_license='Apache-2.0',
        scope='final norm/head applied after only layers 0 and 1; not full-model logits or generation',
        torch=torch.__version__,torch_threads=1,source_dtype='BF16',execution_dtype='F32',
        upstream_oracle_sha256=digest((args.source/'stack.json').read_bytes()),
        source=desc,logits=logits.flatten().tolist(),rows=3,vocabulary=50304,hidden=2048)
    (out/'head.json').write_text(json.dumps(result,indent=2))
    summary=dict(seconds=time.perf_counter()-started,download_seconds=sum(r['seconds'] for r in records),
        new_download_bytes=sum(r['bytes'] for r in records),reference_seconds=reference_seconds,
        logits=logits.numel(),source_bundle_bytes=len(bundle))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))


if __name__=='__main__': main()
