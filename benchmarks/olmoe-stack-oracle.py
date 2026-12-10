"""Development-only two-layer OLMoE oracle, bounded to three supplied tokens.

Reuses verified first-layer evidence, downloads only selected layer-1 tensors.
No tokenizer, full checkpoint, generation or production Python dependency.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import time
from olmoe_range_common import MODEL, REVISION, SHARD, digest, fetch_artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--natural', type=Path, required=True)
    parser.add_argument('--layer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    start = time.perf_counter()
    old = json.loads((args.layer/'layer.json').read_text())
    if old['model'] != MODEL or old['revision'] != REVISION or old['source_license'] != 'Apache-2.0':
        raise ValueError('pinned source mismatch')
    if shutil.disk_usage(args.output.parent).free < 2*1024**3:
        raise ValueError('need 2GiB free for bounded campaign')
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    records = []
    header = json.loads((args.natural/'header.json').read_text())
    index = json.loads((args.natural/'index.json').read_text())['weight_map']
    header_size = struct.unpack('<Q', (args.natural/'prefix.bin').read_bytes())[0]

    def read(directory, desc):
        filename = desc['file']
        if Path(filename).name != filename:
            raise ValueError('noncanonical filename')
        path = directory/filename
        if path.stat().st_size > 33*1024**2:
            raise ValueError('source size limit')
        data = path.read_bytes()
        if len(data) != desc['bytes'] or digest(data) != desc['sha256']:
            raise ValueError('source integrity mismatch')
        size = struct.unpack('<Q', data[:8])[0]
        if not 2 <= size <= 1024**2:
            raise ValueError('header limit')
        views = json.loads(data[8:8+size])
        result = []
        for name in desc['names']:
            v = views[name]; a,b = v['data_offsets']
            if v['dtype'] != 'BF16' or not 0 <= a < b <= len(data)-8-size or b-a != math.prod(v['shape'])*2:
                raise ValueError('source layout mismatch')
            result.append(torch.frombuffer(bytearray(data[8+size+a:8+size+b]),
                dtype=torch.bfloat16).reshape(v['shape']).float())
        return result

    def copy(desc, filename):
        read(args.layer, desc)
        shutil.copyfile(args.layer/desc['file'], out/filename)
        return dict(desc, file=filename)

    def fetch(label, names, shapes):
        views,parts,offset = {},[],0
        for j,(name,shape) in enumerate(zip(names,shapes)):
            v = header[name]; a,b = v['data_offsets']
            if index[name] != SHARD or v['dtype'] != 'BF16' or v['shape'] != shape or b-a != math.prod(shape)*2:
                raise ValueError('pinned tensor layout mismatch')
            if sum(r['bytes'] for r in records)+b-a > 384*1024**2:
                raise ValueError('384MiB new-download cap')
            raw = fetch_artifact(out, records, SHARD, f'{label}-{j}.bin', 8+header_size+a,b-a)
            views[name] = dict(dtype='BF16',shape=shape,data_offsets=[offset,offset+len(raw)])
            parts.append(raw); offset += len(raw)
        views['__metadata__'] = dict(source=MODEL, revision=REVISION)
        encoded = json.dumps(views,separators=(',',':')).encode()
        encoded += b' '*(-len(encoded)%8)
        data = struct.pack('<Q',len(encoded))+encoded+b''.join(parts)
        filename = label+'.safetensors'
        (out/filename).write_bytes(data)
        desc = dict(file=filename,sha256=digest(data),bytes=len(data),names=names)
        return desc,read(out,desc)

    sample = old['samples'][0]
    tokens = sample['tokens'][:3]
    if len(tokens) != 3:
        raise ValueError('expected three-token prefix')
    layer0 = {k:copy(old[k],f'layer-0-{k}.safetensors') for k in ('attention','norms','router')}
    layer0['experts'] = {str(i):copy(old['experts'][str(i)],f'layer-0-expert-{i}.safetensors')
        for i in sorted({r['expert'] for row in sample['routes'][:3] for r in row})}
    layer0['routes'] = sample['routes'][:3]
    embeddings = copy(old['embeddings'],'embeddings.safetensors')
    prefix = 'model.layers.1.'
    layer1 = {}
    layer1['norms'],norms = fetch('layer-1-norms',
        [prefix+n+'.weight' for n in ('input_layernorm','post_attention_layernorm',
         'self_attn.q_norm','self_attn.k_norm')],[[2048]]*4)
    layer1['attention'],projections = fetch('layer-1-attention',
        [prefix+'self_attn.'+p+'_proj.weight' for p in ('q','k','v','o')],[[2048,2048]]*4)
    layer1['router'],router = fetch('layer-1-router',[prefix+'mlp.gate.weight'],[[64,2048]])
    x = torch.tensor(sample['output'][:3*2048]).reshape(3,2048)
    def norm(x,w):
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*w
    normalized = norm(x,norms[0])
    q = norm(F.linear(normalized,projections[0]),norms[2]).reshape(3,16,128).transpose(0,1)
    k = norm(F.linear(normalized,projections[1]),norms[3]).reshape(3,16,128).transpose(0,1)
    v = F.linear(normalized,projections[2]).reshape(3,16,128).transpose(0,1)
    angle = torch.outer(torch.arange(3).float(),1/(10000**(torch.arange(0,128,2).float()/128)))
    angle = torch.cat((angle,angle),-1)
    def rotate(t):
        return t*angle.cos()+torch.cat((-t[...,64:],t[...,:64]),-1)*angle.sin()
    scores = (rotate(q)@rotate(k).transpose(-1,-2))/math.sqrt(128)
    scores.masked_fill_(torch.ones(3,3,dtype=torch.bool).triu(1),float('-inf'))
    attention = F.linear((scores.softmax(-1)@v).transpose(0,1).reshape(3,2048),projections[3])
    residual = x+attention
    hidden = norm(residual,norms[1])
    probs = F.linear(hidden,router[0]).softmax(-1)
    routes = [[dict(expert=i,weight=probs[t,i].item()) for i in
        sorted(range(64),key=lambda i:(-probs[t,i].item(),i))[:8]] for t in range(3)]
    layer1['routes'] = routes
    layer1['experts'] = {}
    ffn = torch.zeros_like(hidden)
    for i in sorted({r['expert'] for row in routes for r in row}):
        desc,weights = fetch(f'layer-1-expert-{i}',
            [prefix+f'mlp.experts.{i}.{p}.weight' for p in ('gate_proj','up_proj','down_proj')],
            [[1024,2048],[1024,2048],[2048,1024]])
        layer1['experts'][str(i)] = desc
        for t,row in enumerate(routes):
            for r in row:
                if r['expert'] == i:
                    ffn[t] += F.linear(F.silu(F.linear(hidden[t],weights[0]))*
                        F.linear(hidden[t],weights[1]),weights[2])*r['weight']
        print(f'Prepared layer-1 expert {i}',flush=True)
    result = dict(schema='decoder-stack-v1',model=MODEL,revision=REVISION,source_license='Apache-2.0',
        torch=torch.__version__,torch_threads=1,source_dtype='BF16',execution_dtype='F32',
        top_k=8,normalization='full-softmax',tokens=tokens,embedding_ids=old['embedding_ids'],
        embeddings=embeddings,layers=[layer0,layer1],output=(residual+ffn).flatten().tolist(),
        upstream_oracle_sha256=digest((args.layer/'layer.json').read_bytes()))
    (out/'stack.json').write_text(json.dumps(result,indent=2))
    summary = dict(seconds=time.perf_counter()-start,tokens=3,layers=2,
        unique_experts_per_layer=[len(l['experts']) for l in result['layers']],
        new_download_bytes=sum(r['bytes'] for r in records),download_seconds=sum(r['seconds'] for r in records))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
