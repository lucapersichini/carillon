"""All sixteen OLMoE layers, one-token prefill, selected experts only.

Development PyTorch reference, not a production downloader or generation loop.
Resume only after the previous invocation has exited. Raw responses stay local.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import threading
import time
from olmoe_range_common import MODEL, REVISION, digest, fetch_artifact


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--natural',type=Path,required=True)
    p.add_argument('--stack',type=Path,required=True)
    p.add_argument('--head',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tokenizers-path',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--offline',action='store_true',help='requires resume; reject any missing or invalid cached range')
    args=p.parse_args()
    if args.offline and not args.resume: raise ValueError('offline requires resume')
    sys.path.insert(0,str(args.tokenizers_path.resolve()))
    import torch
    import torch.nn.functional as F
    import tokenizers
    torch.set_num_threads(1)
    if tokenizers.__version__!='0.22.1': raise ValueError('tokenizers version mismatch')
    start=time.perf_counter()
    old=json.loads((args.stack/'stack.json').read_text(encoding='utf-8'))
    old_head=json.loads((args.head/'head.json').read_text(encoding='utf-8'))
    config=json.loads((args.natural/'config.json').read_text(encoding='utf-8'))
    if any(o['model']!=MODEL or o['revision']!=REVISION or o['source_license']!='Apache-2.0' for o in (old,old_head)):
        raise ValueError('pinned model mismatch')
    if old_head['upstream_oracle_sha256']!=digest((args.stack/'stack.json').read_bytes()):
        raise ValueError('upstream reference mismatch')
    expected=dict(hidden_size=2048,intermediate_size=1024,num_experts=64,num_experts_per_tok=8,
        num_hidden_layers=16,num_attention_heads=16,num_key_value_heads=16,vocab_size=50304,
        rope_theta=10000.,max_position_embeddings=4096,attention_bias=False,clip_qkv=None,
        rope_scaling=None,norm_topk_prob=False,tie_word_embeddings=False,hidden_act='silu')
    if any(config.get(k)!=v for k,v in expected.items()): raise ValueError('unsupported architecture')
    if config.get('rms_norm_eps',1e-5)!=1e-5: raise ValueError('unsupported normalization epsilon')
    token_data=(args.natural/'tokenizer.json').read_bytes()
    token_sha=digest(token_data)
    if token_sha!='a094266ac6c4982efba277bc251349a5a6d6ad37efb39a2a90f53d8be2a40a40':
        raise ValueError('tokenizer source mismatch')
    tokenizer=tokenizers.Tokenizer.from_buffer(token_data)
    tokens=tokenizer.encode('The',add_special_tokens=False).ids
    if len(tokens)!=1 or tokens!=old['tokens'][:1]: raise ValueError('one-token prompt contract')
    out=args.output.resolve()
    if not args.resume:
        if shutil.disk_usage(out.parent).free<6*1024**3: raise ValueError('need 6GiB free before preparation')
        out.mkdir(exist_ok=False)
    elif not out.is_dir(): raise ValueError('resume directory missing')
    identity=dict(model=MODEL,revision=REVISION,tokenizer_sha256=token_sha,prompt='The',tokens=tokens,
        upstream_stack_sha256=digest((args.stack/'stack.json').read_bytes()),head_sha256=old_head['source']['sha256'])
    identity_path=out/'preparation-identity.json'
    if args.resume:
        if json.loads(identity_path.read_text())!=identity: raise ValueError('resume identity mismatch')
    else: identity_path.write_text(json.dumps(identity,indent=2))
    records=json.loads((out/'downloads.json').read_text()) if args.resume and (out/'downloads.json').exists() else []
    if args.resume:
        known={(r['file'],r['start'],r['bytes'],r['sha256']) for r in records}
        for journal in out.glob('*.download.json'):
            saved=json.loads(journal.read_text())
            if len(saved)!=1: raise ValueError('invalid individual range journal')
            r=saved[0];key=(r['file'],r['start'],r['bytes'],r['sha256'])
            if key not in known: records.append(r);known.add(key)
        if len(records)>1024: raise ValueError('download record bound')
    bundles=json.loads((out/'bundles.json').read_text()) if args.resume and (out/'bundles.json').exists() else {}
    lock=threading.Lock();reserved=0;download_calls=0
    def fetch(shard,filename,offset,count):
        nonlocal reserved,download_calls
        with lock:
            for r in reversed(records):
                path=out/filename
                if r['file']==filename and r['start']==offset and r['bytes']==count and path.is_file():
                    data=path.read_bytes()
                    if len(data)==count and digest(data)==r['sha256']: return data
            if args.offline: raise ValueError('offline resume requires verified cached range')
            if sum(r['bytes'] for r in records)+reserved+count>2*1024**3: raise ValueError('2GiB new download budget')
            if shutil.disk_usage(out).free<1024**3+2*(reserved+count): raise ValueError('1GiB free-space reserve')
            reserved+=count
            download_calls+=1
        try:
            local=[]
            data=fetch_artifact(out,local,shard,filename,offset,count,record_filename=filename+'.download.json')
            with lock:
                records.extend(local);(out/'downloads.json').write_text(json.dumps(records,indent=2))
            return data
        finally:
            with lock: reserved-=count
    index=json.loads((args.natural/'index.json').read_text())['weight_map']
    headers={}
    for number in range(1,4):
        shard=f'model-{number:05}-of-00003.safetensors'
        size=struct.unpack('<Q',fetch(shard,f'shard-{number}-prefix.bin',0,8))[0]
        if not 2<=size<=1024**2: raise ValueError('header bound')
        headers[shard]=(size,json.loads(fetch(shard,f'shard-{number}-header.json',8,size)))
    def read(directory,desc,shapes):
        if Path(desc['file']).name!=desc['file']: raise ValueError('noncanonical source filename')
        path=directory/desc['file']
        if path.stat().st_size>224*1024**2: raise ValueError('bundle byte bound')
        data=path.read_bytes()
        if len(data)!=desc['bytes'] or digest(data)!=desc['sha256']: raise ValueError('bundle digest mismatch')
        size=struct.unpack('<Q',data[:8])[0]
        if not 2<=size<=1024**2: raise ValueError('bundle header bound')
        views=json.loads(data[8:8+size]);weights=[]
        if len(desc['names'])!=len(shapes): raise ValueError('selection mismatch')
        for name,shape in zip(desc['names'],shapes):
            view=views[name];a,b=view['data_offsets']
            if view['dtype']!='BF16' or view['shape']!=shape or not 0<=a<b<=len(data)-8-size or b-a!=math.prod(shape)*2:
                raise ValueError('bundle layout mismatch')
            w=torch.frombuffer(bytearray(data[8+size+a:8+size+b]),dtype=torch.bfloat16).reshape(shape).float()
            if not torch.isfinite(w).all(): raise ValueError('nonfinite source')
            weights.append(w)
        return weights
    def remember(label,desc):
        bundles[label]=desc;(out/'bundles.json').write_text(json.dumps(bundles,indent=2))
    def link(label,directory,desc,shapes):
        read(directory,desc,shapes)
        filename=label+'.safetensors';path=out/filename
        if not path.exists(): path.hardlink_to((directory/desc['file']).resolve())
        new=dict(desc,file=filename);read(out,new,shapes);remember(label,new);return new
    def obtain(label,names,shapes,reuse=None):
        if label in bundles:
            desc=bundles[label]
            if desc['names']!=names: raise ValueError('resume tensor selection mismatch')
            return desc,read(out,desc,shapes)
        if reuse:
            directory,desc=reuse
            if desc['names']!=names: raise ValueError('reuse tensor selection mismatch')
            new=link(label,directory,desc,shapes);return new,read(out,new,shapes)
        views,parts,position={},[],0
        requests=[]
        for j,(name,shape) in enumerate(zip(names,shapes)):
            shard=index[name];size,header=headers[shard];v=header[name];a,b=v['data_offsets']
            if v['dtype']!='BF16' or v['shape']!=shape or b-a!=math.prod(shape)*2: raise ValueError('checkpoint layout mismatch')
            requests.append((shard,f'{label}-{j}.bin',8+size+a,b-a))
        with ThreadPoolExecutor(max_workers=3) as pool:
            parts=list(pool.map(lambda r:fetch(*r),requests))
        for name,shape,raw in zip(names,shapes,parts):
            views[name]=dict(dtype='BF16',shape=shape,data_offsets=[position,position+len(raw)])
            position+=len(raw)
        encoded=json.dumps(views,separators=(',',':')).encode();encoded+=b' '*(-len(encoded)%8)
        data=struct.pack('<Q',len(encoded))+encoded+b''.join(parts);filename=label+'.safetensors'
        (out/filename).write_bytes(data)
        desc=dict(file=filename,sha256=digest(data),bytes=len(data),names=names)
        weights=read(out,desc,shapes);remember(label,desc);return desc,weights
    # Existing immutable snapshots are hard-linked, avoiding duplicate data.
    embedding_desc=link('embeddings',args.stack,old['embeddings'],[[len(old['embedding_ids']),2048]])
    table=read(out,embedding_desc,[[len(old['embedding_ids']),2048]])[0]
    x=table[old['embedding_ids'].index(tokens[0])].reshape(1,2048)
    (out/'tokenizer.json').write_bytes(token_data)
    layers=[];reference_seconds=0.
    def norm(x,w): return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*w
    for layer in range(16):
        prefix=f'model.layers.{layer}.';d={}
        def get(kind,names,shapes):
            reuse=(args.stack,old['layers'][layer][kind]) if layer<2 else None
            return obtain(f'layer-{layer}-{kind}',names,shapes,reuse)
        d['norms'],ns=get('norms',[prefix+n+'.weight' for n in
            ('input_layernorm','post_attention_layernorm','self_attn.q_norm','self_attn.k_norm')],[[2048]]*4)
        d['attention'],ws=get('attention',[prefix+'self_attn.'+p+'_proj.weight' for p in ('q','k','v','o')],[[2048,2048]]*4)
        d['router'],router=get('router',[prefix+'mlp.gate.weight'],[[64,2048]])
        before=time.perf_counter()
        h=norm(x,ns[0]);q=norm(F.linear(h,ws[0]),ns[2]).reshape(1,16,128).transpose(0,1)
        k=norm(F.linear(h,ws[1]),ns[3]).reshape(1,16,128).transpose(0,1)
        v=F.linear(h,ws[2]).reshape(1,16,128).transpose(0,1)
        # Position zero: RoPE is the identity; score still uses actual Q/K.
        a=((q@k.transpose(-1,-2))/math.sqrt(128)).softmax(-1)@v
        residual=x+F.linear(a.transpose(0,1).reshape(1,2048),ws[3]);h=norm(residual,ns[1])
        probs=F.linear(h,router[0]).softmax(-1)[0]
        routes=[dict(expert=i,weight=probs[i].item()) for i in sorted(range(64),key=lambda i:(-probs[i].item(),i))[:8]]
        result=torch.zeros_like(h);reference_seconds+=time.perf_counter()-before;d['experts']={}
        for r in sorted(routes,key=lambda r:r['expert']):
            i=r['expert'];reuse=(args.stack,old['layers'][layer]['experts'][str(i)]) if layer<2 else None
            desc,weights=obtain(f'layer-{layer}-expert-{i}',[prefix+f'mlp.experts.{i}.{p}.weight'
                for p in ('gate_proj','up_proj','down_proj')],[[1024,2048],[1024,2048],[2048,1024]],reuse)
            before=time.perf_counter()
            result+=F.linear(F.silu(F.linear(h,weights[0]))*F.linear(h,weights[1]),weights[2])*r['weight']
            reference_seconds+=time.perf_counter()-before;d['experts'][str(i)]=desc;del weights
        x=residual+result;d['routes']=[routes];d['output']=x.flatten().tolist();layers.append(d)
        (out/'progress.json').write_text(json.dumps(dict(completed_layers=layer+1,new_download_bytes=sum(r['bytes'] for r in records)),indent=2))
        print(f'Completed layer {layer+1}/16',flush=True)
        del ns,ws,router
    head_desc=link('output',args.head,old_head['source'],[[2048],[50304,2048]])
    ns,w=read(out,head_desc,[[2048],[50304,2048]])
    before=time.perf_counter();logits=F.linear(norm(x,ns),w).flatten();selected=int(logits.argmax())
    reference_seconds+=time.perf_counter()-before
    result=dict(schema='full-prefill-v1',model=MODEL,revision=REVISION,source_license='Apache-2.0',
        prompt='The',tokens=tokens,embedding_ids=old['embedding_ids'],embeddings=embedding_desc,
        tokenizer_sha256=token_sha,layers=layers,head=head_desc,logits=logits.tolist(),
        next_token_id=selected,next_token_text=tokenizer.decode([selected],skip_special_tokens=False),
        torch=torch.__version__,torch_threads=1,source_dtype='BF16',execution_dtype='F32')
    (out/'full.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    summary=dict(seconds=time.perf_counter()-start,download_seconds=sum(r['seconds'] for r in records),
        new_download_bytes=sum(r['bytes'] for r in records),reference_seconds=reference_seconds,
        layers=16,tokens=1,expert_invocations=128,selected_expert_bundles=sum(len(l['experts']) for l in layers),
        logits=len(logits),hardlinked_reuse=True,resumed=args.resume,max_concurrent_ranges=3,
        request_seconds_overlap=True,offline=args.offline,download_calls_this_invocation=download_calls)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))


if __name__=='__main__': main()
