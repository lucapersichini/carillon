"""Local-only directory adapter: flatten (layer, expert) to layer*64+expert.

The concatenated router is catalog metadata only. Actual decoder routing still
uses the sixteen individual pretrained routers. Immutable bundles are hard-linked.
"""
import argparse
import json
from pathlib import Path
import struct
from olmoe_range_common import MODEL, REVISION, digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    oracle=json.loads((source/'generation.json').read_text())
    if oracle['schema']!='full-generation-v1' or oracle['model']!=MODEL or oracle['revision']!=REVISION or len(oracle['layers'])!=16:
        raise ValueError('unsupported generation source')
    out.mkdir(exist_ok=False);parts=[];experts={}
    def checked(d):
        if Path(d['file']).name!=d['file']: raise ValueError('noncanonical source')
        path=source/d['file']
        if path.stat().st_size>33*1024**2: raise ValueError('source size bound')
        data=path.read_bytes()
        if len(data)!=d['bytes'] or digest(data)!=d['sha256']: raise ValueError('source integrity')
        return data
    for layer,d in enumerate(oracle['layers']):
        rd=d['router'];data=checked(rd);size=struct.unpack('<Q',data[:8])[0]
        if not 2<=size<=1024**2: raise ValueError('router header bound')
        view=json.loads(data[8:8+size])[rd['names'][0]];start,end=view['data_offsets']
        if view['dtype']!='BF16' or view['shape']!=[64,2048] or end-start!=64*2048*2:
            raise ValueError('router shape')
        raw=data[8+size+start:8+size+end]
        if len(raw)!=end-start: raise ValueError('router data length')
        parts.append(raw)
        if not 8<=len(d['experts'])<=16: raise ValueError('selected expert count')
        for name,ed in d['experts'].items():
            i=int(name)
            if str(i)!=name or not 0<=i<64: raise ValueError('expert coordinate')
            checked(ed);flat=layer*64+i
            (out/f'expert-{flat}.safetensors').hardlink_to(source/ed['file'])
            experts[str(flat)]=dict(sha256=ed['sha256'],names=ed['names'])
    name='directory.router.weight';raw=b''.join(parts)
    encoded=json.dumps({name:dict(dtype='BF16',shape=[1024,2048],data_offsets=[0,len(raw)])},separators=(',',':')).encode()
    encoded+=b' '*(-len(encoded)%8);data=struct.pack('<Q',len(encoded))+encoded+raw
    (out/'router.safetensors').write_bytes(data)
    manifest=dict(format='mesh-gated-catalog-v1',normalization='full-softmax',model=MODEL,revision=REVISION,
        input_size=2048,hidden_size=1024,total_experts=1024,top_k=8,expert_dtype='bf16',
        router=dict(sha256=digest(data),names=[name]),experts=experts)
    (out/'catalog.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(experts=len(experts),router_bytes=len(data),hardlinked_experts=True)))


if __name__=='__main__': main()
