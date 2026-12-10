"""Complete first-layer FFN/residual oracle for every saved natural token.

Development only. Reuses independently computed first-attention phases and
fetches only missing selected expert tensors, never a complete checkpoint.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import time
from olmoe_range_common import MODEL, REVISION, SHARD, PREFIX, digest, fetch_artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='trusted natural oracle directory')
    parser.add_argument('--reuse', type=Path, help='optional earlier verified sparse oracle directory')
    parser.add_argument('--output', type=Path, required=True, help='new dedicated output directory')
    args = parser.parse_args()
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    started = time.perf_counter()
    phase = json.loads((args.source/'attention.json').read_text())
    source = json.loads((args.source/'oracle.json').read_text())
    if (source['model'] != MODEL or source['revision'] != REVISION or phase['revision'] != REVISION
            or source.get('license') != 'Apache-2.0'):
        raise ValueError('model/revision mismatch')
    if len(phase['samples']) != 2 or any(not 1 <= len(s['tokens']) <= 32 for s in phase['samples']):
        raise ValueError('expected two bounded sequences')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    records = []

    def load_bundle(directory, desc, filename):
        if desc['file'] != filename:
            raise ValueError('noncanonical bundle filename')
        path = directory/filename
        if path.stat().st_size > 33*1024*1024:
            raise ValueError('source byte limit')
        data = path.read_bytes()
        if len(data) != desc['bytes'] or digest(data) != desc['sha256']:
            raise ValueError('source integrity mismatch')
        size = struct.unpack('<Q', data[:8])[0]
        if not 2 <= size <= 1024*1024:
            raise ValueError('source header limit')
        views = json.loads(data[8:8+size])
        weights = []
        for name in desc['names']:
            v = views[name]
            a,b = v['data_offsets']
            if v['dtype'] != 'BF16' or b-a != math.prod(v['shape'])*2:
                raise ValueError('unsupported source layout')
            weights.append(torch.frombuffer(bytearray(data[8+size+a:8+size+b]),
                dtype=torch.bfloat16).reshape(v['shape']).float())
        shutil.copyfile(path, out/filename)
        return weights

    router = load_bundle(args.source, source['router'], 'router.safetensors')[0]
    if list(router.shape) != [64,2048]:
        raise ValueError('router geometry mismatch')
    for label in ('embeddings','attention','norms'):
        del_weights = load_bundle(args.source, phase[label], label+'.safetensors')
        del del_weights
    samples = []
    for s in phase['samples']:
        n = len(s['tokens'])
        hidden = torch.tensor(s['hidden'], dtype=torch.float32).reshape(n,2048)
        residual = torch.tensor(s['residual'], dtype=torch.float32).reshape(n,2048)
        probs = F.linear(hidden, router).softmax(-1)
        routes = [[dict(expert=i,weight=probs[t,i].item()) for i in
                   sorted(range(64),key=lambda i:(-probs[t,i].item(),i))[:8]] for t in range(n)]
        samples.append(dict(name=s['name'],tokens=s['tokens'],routes=routes,
            _hidden=hidden,_residual=residual,_ffn=torch.zeros_like(hidden),reference_expert_seconds=0.))
    del router
    available = {k:(args.source,v) for k,v in source['experts'].items()}
    if args.reuse:
        old = json.loads((args.reuse/'oracle.json').read_text())
        if old['model'] != MODEL or old['revision'] != REVISION:
            raise ValueError('reuse revision mismatch')
        for k,v in old['experts'].items():
            available.setdefault(k,(args.reuse,v))
    needed = sorted({r['expert'] for s in samples for row in s['routes'] for r in row})
    missing = [i for i in needed if str(i) not in available]
    if len(missing)*12*1024*1024 > 384*1024*1024:
        raise ValueError('new weight download exceeds 384MiB campaign limit')
    print(json.dumps(dict(selected_experts=len(needed),missing_experts=len(missing),
                         new_weight_bytes=len(missing)*12*1024*1024)),flush=True)
    header_size = struct.unpack('<Q',(args.source/'prefix.bin').read_bytes())[0]
    header = json.loads((args.source/'header.json').read_text())
    index = json.loads((args.source/'index.json').read_text())['weight_map']
    experts = {}
    for i in needed:
        filename = f'expert-{i}.safetensors'
        if str(i) in available:
            directory, desc = available[str(i)]
            weights = load_bundle(directory,desc,filename)
        else:
            names = [PREFIX+f'experts.{i}.{p}.weight' for p in ('gate_proj','up_proj','down_proj')]
            shapes = [[1024,2048],[1024,2048],[2048,1024]]
            views,parts,offset = {},[],0
            for j,(name,shape) in enumerate(zip(names,shapes)):
                v = header[name]
                a,b = v['data_offsets']
                if index[name] != SHARD or v['dtype'] != 'BF16' or v['shape'] != shape or b-a != math.prod(shape)*2:
                    raise ValueError('unexpected checkpoint tensor layout')
                raw = fetch_artifact(out,records,SHARD,f'expert-{i}-{j}.bin',8+header_size+a,b-a)
                views[name] = dict(dtype='BF16',shape=shape,data_offsets=[offset,offset+len(raw)])
                parts.append(raw); offset+=len(raw)
            views['__metadata__'] = dict(source=MODEL,revision=REVISION,scope=f'expert-{i}')
            encoded = json.dumps(views,separators=(',',':')).encode()
            encoded += b' '*(-len(encoded)%8)
            data = struct.pack('<Q',len(encoded))+encoded+b''.join(parts)
            (out/filename).write_bytes(data)
            desc = dict(file=filename,sha256=digest(data),bytes=len(data),names=names)
            weights = [torch.frombuffer(bytearray(p),dtype=torch.bfloat16).reshape(s).float()
                       for p,s in zip(parts,shapes)]
        if [list(w.shape) for w in weights] != [[1024,2048],[1024,2048],[2048,1024]]:
            raise ValueError('expert geometry mismatch')
        experts[str(i)] = desc
        for s in samples:
            for t, route in enumerate(s['routes']):
                selected = next((r for r in route if r['expert']==i),None)
                if selected:
                    before = time.perf_counter()
                    with torch.inference_mode():
                        x = s['_hidden'][t]
                        s['_ffn'][t] += F.linear(F.silu(F.linear(x,weights[0]))*
                                                F.linear(x,weights[1]),weights[2])*selected['weight']
                    s['reference_expert_seconds'] += time.perf_counter()-before
        del weights
        (out/'progress.json').write_text(json.dumps(experts,indent=2))
        print(f'Prepared expert {i}',flush=True)
    for s in samples:
        s['output'] = (s.pop('_ffn')+s.pop('_residual')).flatten().tolist()
        del s['_hidden']
    result = dict(schema='complete-layer-v1',model=MODEL,revision=REVISION,torch=torch.__version__,
        torch_threads=1,source_dtype='BF16',execution_dtype='F32',normalization='full-softmax',
        top_k=8,embedding_ids=phase['embedding_ids'],
        embeddings=phase['embeddings'],attention=phase['attention'],norms=phase['norms'],
        router=source['router'],experts=experts,samples=samples,
        upstream_oracle_sha256=digest((args.source/'attention.json').read_bytes()),
        source_license='Apache-2.0')
    (out/'layer.json').write_text(json.dumps(result,indent=2))
    summary = dict(seconds=time.perf_counter()-started,tokens=[len(s['tokens']) for s in samples],
        expert_calls=sum(len(row) for s in samples for row in s['routes']),unique_experts=len(experts),
        new_download_bytes=sum(r['bytes'] for r in records),download_seconds=sum(r['seconds'] for r in records))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
