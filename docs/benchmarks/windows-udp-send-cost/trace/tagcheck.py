"""PERF-295: (1) is the pool-tag list really the 4,096-slot table in slot order (slot = hash + displacement), and how far are entries from their home slot;
(2) which pool tags does the filtering platform's per-classification allocation use, and are they among the 4,096 in the main table or among the overflow."""
import struct
import ctypes
import collections
from resolve import dbg, H, buf, sym, SYMBOL_INFO

rows = [tuple(int(x) for x in l.split(',')) for l in open('pooltags_order.csv')]
tags = [r[0] for r in rows]


def home(t, mask=4095):
    x = (t & 0x7fffffff) * 0x9e5f
    return ((x ^ (x >> 32)) & 0xffffffff) & mask


def ascii4(t):
    return ''.join(chr(b) if 32 <= b < 127 else '?' for b in t.to_bytes(4, 'little'))


main = tags[:4096]
disp = [(i - home(t)) % 4096 for i, t in enumerate(main)]
c = collections.Counter(disp)
print('main part (first 4096 entries of the list): slot = list index; distance from the home slot of the tag\'s hash:')
print('   at home', c[0], 'of 4096;  within 3 slots', sum(v for k, v in c.items() if k <= 3), ';  more than 50 slots away', sum(v for k, v in c.items() if k > 50), ';  largest', max(disp))
print('   mean distance', round(sum(disp) / len(disp), 1), ' (a table with 55 % load would have about 1)')
print('overflow part (the other', len(tags) - 4096, 'entries, expansion table), first ones:', [ascii4(t) for t in tags[4096:4112]])

# the tags used where the filtering platform allocates its per-classification cache
sym.contents.MaxNameLen = 400
mods = {'NETIO.SYS': r'C:\Windows\System32\drivers\NETIO.SYS'}
data = open(mods['NETIO.SYS'], 'rb').read()
pe = struct.unpack_from('<I', data, 0x3c)[0]
nsec = struct.unpack_from('<H', data, pe + 6)[0]
opt = pe + 24
sec0 = opt + struct.unpack_from('<H', data, pe + 20)[0]
secs = []
for i in range(nsec):
    o = sec0 + 40 * i
    vsize, vaddr, rsize, rptr = struct.unpack_from('<IIII', data, o + 8)
    secs.append((vaddr, max(vsize, rsize), rptr))
nbase = 0xfffff80778b70000


def off(rva):
    for va, sz, rp in secs:
        if va <= rva < va + sz:
            return rva - va + rp


index_of = {t: i for i, t in enumerate(tags)}
for fname in ('OptionalCacheEffectiveMatchedFilters', 'OptionalReleaseEffectiveMatchedFilters', 'ArbitrateAndEnforce', 'ProcessCallout'):
    if not dbg.SymFromName(H, f'NETIO!{fname}'.encode(), buf):
        print(fname, 'not found')
        continue
    addr, size = sym.contents.Address, sym.contents.Size
    code = data[off(addr - nbase):off(addr - nbase) + max(size, 400)]
    found = []
    for i in range(len(code) - 6):
        if code[i] == 0x41 and code[i + 1] == 0xb8:   # mov r8d, imm32 : the tag argument of ExAllocatePool2 / ExAllocatePoolWithTag (3rd argument)
            t = struct.unpack_from('<I', code, i + 2)[0]
            s = ascii4(t)
            if all(ch.isprintable() or ch == '?' for ch in s) and sum(ch.isalpha() for ch in s) >= 3:
                found.append((s, t))
    print(f'{fname}: size {size:#x}; tag arguments in the code:', [(s, ('main slot ' + str(index_of[t]) if index_of.get(t, 99999) < 4096 else 'OVERFLOW entry ' + str(index_of[t]) if t in index_of else 'not in list')) for s, t in found])
