"""PERF-295: inside ExAllocateHeapPool and ExFreePoolWithTag, how much of the time is the hash-probe loop (long chains) and how much the rest."""
import pickle
import collections
from resolve import where, label, dbg, SYMBOL_INFO, buf, sym
import ctypes

samples = pickle.load(open('samples.pkl', 'rb'))
base = 0xfffff807e5800000
ss = [s for s in samples if s['proc'] == 'tr_loop.exe']
sender = collections.Counter(s['tid'] for s in ss).most_common(1)[0][0]
mine = [s for s in ss if s['tid'] == sender]
n = len(mine)


def func_start(addr):
    disp = ctypes.c_uint64(0)
    dbg.SymFromAddr(__import__('resolve').H, addr, ctypes.byref(disp), buf)
    return addr - disp.value


for fname, loop_rvas in (('ExAllocateHeapPool', (0xb82afb, 0xb82b29)), ('ExFreePoolWithTag', (0x35e064, 0x35e0a0))):
    inside = [s for s in mine if label(s['leaf']).split('+')[0].endswith(fname)]
    start = func_start(int(inside[0]['pc'], 16))
    print(f'\n{fname}: starts at RVA {start - base:#x}; {len(inside)} samples = {len(inside) / n * 100:.1f} % of the sending thread')
    by_off = collections.Counter((int(s['pc'], 16) - start) for s in inside)
    lo, hi = loop_rvas[0] - (start - base), loop_rvas[1] - (start - base)
    in_loop = sum(c for off, c in by_off.items() if lo <= off < hi)
    print(f'   the probe loop spans offsets {lo:#x}..{hi:#x}: {in_loop / len(inside) * 100:.1f} % of this function\'s samples are inside that loop')
    print('   top offsets (offset: % of this function\'s samples):', [(hex(o), round(c / len(inside) * 100, 1)) for o, c in by_off.most_common(10)])
