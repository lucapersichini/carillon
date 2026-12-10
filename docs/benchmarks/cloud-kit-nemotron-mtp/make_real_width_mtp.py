"""The real-width stand-in checkpoint (3 layers of the real widths, random weights: made by make_real_width.py) PLUS the draft layer of Nemotron 3.5 Lightning at its REAL widths and tensor names, random weights, so that the ring's
draft layer is rehearsed at the sizes it will have (eh_proj 2688 x 5376, the attention of 32 heads, 128 experts of 1856 neurons and a shared expert of 3712). The new directory hard-links the stand-in's files (no copy) and adds
`mtp.safetensors` (2.7 GB). Usage: python -I make_real_width_mtp.py REAL_WIDTH_DIR OUT_DIR  (numpy only)."""
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for name in ('config.json', 'model.safetensors'):
    target = out / name
    if not target.exists():
        os.link(src / name, target)
cfg = json.loads((src / 'config.json').read_text())
H = cfg['hidden_size']
nh, nkv, hd = cfg['num_attention_heads'], cfg['num_key_value_heads'], cfg['head_dim']
E, W, S = cfg['n_routed_experts'], cfg['moe_intermediate_size'], cfg['moe_shared_expert_intermediate_size']
rng = np.random.default_rng(5)


def bf16(a):
    return (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def mat(rows, cols):
    return lambda: bf16(rng.standard_normal((rows, cols), dtype=np.float32) / cols ** 0.5)


def vec(n):
    return lambda: bf16(1.0 + 0.1 * rng.standard_normal(n, dtype=np.float32))


plan = []   # (name, dtype, shape, maker)
plan.append(('mtp.layers.0.eh_proj.weight', 'BF16', [H, 2 * H], mat(H, 2 * H)))
for n in ('enorm', 'hnorm', 'norm'):
    plan.append(('mtp.layers.0.%s.weight' % n, 'BF16', [H], vec(H)))
for n, (r, c) in dict(q_proj=(nh * hd, H), k_proj=(nkv * hd, H), v_proj=(nkv * hd, H), o_proj=(H, nh * hd)).items():
    plan.append(('mtp.layers.0.mixer.%s.weight' % n, 'BF16', [r, c], mat(r, c)))
plan.append(('mtp.layers.1.norm.weight', 'BF16', [H], vec(H)))
plan.append(('mtp.layers.1.final_layernorm.weight', 'BF16', [H], vec(H)))
plan.append(('mtp.layers.1.mixer.gate.weight', 'F32', [E, H], lambda: (0.6 * rng.standard_normal((E, H), dtype=np.float32))))
plan.append(('mtp.layers.1.mixer.gate.e_score_correction_bias', 'F32', [E], lambda: (0.1 * rng.standard_normal(E, dtype=np.float32))))
for e in range(E):
    plan.append(('mtp.layers.1.mixer.experts.%d.up_proj.weight' % e, 'BF16', [W, H], mat(W, H)))
    plan.append(('mtp.layers.1.mixer.experts.%d.down_proj.weight' % e, 'BF16', [H, W], mat(H, W)))
plan.append(('mtp.layers.1.mixer.shared_experts.up_proj.weight', 'BF16', [S, H], mat(S, H)))
plan.append(('mtp.layers.1.mixer.shared_experts.down_proj.weight', 'BF16', [H, S], mat(H, S)))
header, offset = {}, 0
for name, dtype, shape, _ in plan:
    size = int(np.prod(shape)) * (2 if dtype == 'BF16' else 4)
    header[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [offset, offset + size]}
    offset += size
hb = json.dumps(header, separators=(',', ':')).encode()
hb += b' ' * ((8 - len(hb) % 8) % 8)
with open(out / 'mtp.safetensors', 'wb') as f:
    f.write(struct.pack('<Q', len(hb)) + hb)
    for name, dtype, shape, make in plan:
        f.write(make().tobytes())
print('wrote', out / 'mtp.safetensors', offset / 1e9, 'GB,', len(plan), 'tensors')
