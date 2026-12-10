"""Separate upstream hidden-state and F32 head-reduction error; local only."""
import argparse
import json
from pathlib import Path
import struct
import time
from olmoe_range_common import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--diagnostics',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1);started=time.perf_counter()
    oracle=json.loads((args.source/'full.json').read_text(encoding='utf-8'))
    native=json.loads(args.diagnostics.read_text(encoding='utf-8'))
    if len(native['hidden'])!=2048 or len(native['logits'])!=50304: raise ValueError('diagnostic bounds')
    desc=oracle['head'];data=(args.source/'output.safetensors').read_bytes()
    if len(data)!=desc['bytes'] or digest(data)!=desc['sha256']: raise ValueError('head integrity')
    size=struct.unpack('<Q',data[:8])[0];header=json.loads(data[8:8+size]);weights=[]
    for name in desc['names']:
        v=header[name];a,b=v['data_offsets']
        if v['dtype']!='BF16': raise ValueError('head dtype')
        weights.append(torch.frombuffer(bytearray(data[8+size+a:8+size+b]),dtype=torch.bfloat16).reshape(v['shape']).float())
    n,w=weights;native_h=torch.tensor(native['hidden']);ref_h=torch.tensor(oracle['layers'][-1]['output'])
    def head(h,n,w): return F.linear(h*torch.rsqrt(h.square().mean(-1,keepdim=True)+1e-5)*n,w)
    reference=torch.tensor(oracle['logits'],dtype=torch.float64)
    actual=torch.tensor(native['logits'],dtype=torch.float64)
    recomputed=head(ref_h,n,w).double();from_native=head(native_h,n,w).double()
    w64=w.double();n64=n.double()
    exact_ref=head(ref_h.double(),n64,w64);exact_native=head(native_h.double(),n64,w64)
    def compare(a,b):
        d=(a-b).abs()
        return dict(values=d.numel(),max_abs_error=d.max().item(),
            original_tolerance_violations=int((d>2e-5+2e-4*b.abs()).sum()),
            full_depth_absolute_1e_minus4_tolerance_violations=int((d>1e-4+2e-4*b.abs()).sum()))
    result=dict(scope='one-token full-depth F32 reduction diagnostics, no performance comparison',
        native_hidden_vs_reference=compare(native_h.double(),ref_h.double()),
        native_logits_vs_reference=compare(actual,reference),
        reference_recomputed_f32=compare(recomputed,reference),
        torch_head_from_native_hidden_vs_reference=compare(from_native,reference),
        native_vs_torch_head_same_native_hidden=compare(actual,from_native),
        reference_f32_vs_f64=compare(reference,exact_ref),
        native_logits_vs_f64_head_same_native_hidden=compare(actual,exact_native),
        native_next_token=int(actual.argmax()),reference_next_token=int(reference.argmax()),
        max_intermediate_abs_error=max(c['max_abs_error'] for c in native['layer_checks']),
        seconds=time.perf_counter()-started)
    with args.output.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__': main()
