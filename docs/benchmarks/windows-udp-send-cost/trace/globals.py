"""PERF-295: which kernel variables does the hot probe loop read (table base, mask)? Name them with the public symbols."""
import struct
from resolve import where

base = 0xfffff807e5800000
data = open(r'C:\Windows\System32\ntoskrnl.exe', 'rb').read()
pe = struct.unpack_from('<I', data, 0x3c)[0]
nsec = struct.unpack_from('<H', data, pe + 6)[0]
opt = pe + 24
sec0 = opt + struct.unpack_from('<H', data, pe + 20)[0]
secs = []
for i in range(nsec):
    o = sec0 + 40 * i
    vsize, vaddr, rsize, rptr = struct.unpack_from('<IIII', data, o + 8)
    secs.append((vaddr, max(vsize, rsize), rptr))


def off(rva):
    for va, sz, rp in secs:
        if va <= rva < va + sz:
            return rva - va + rp


for label_, start_rva, end_rva in (('ExAllocateHeapPool probe loop', 0x35e064 - 0x180, 0x35e064 + 0x20), ('ExFreePoolWithTag probe loop', 0xb82afb - 0x180, 0xb82afb + 0x20)):
    print('\n' + label_)
    o0 = off(start_rva)
    chunk = data[o0:o0 + (end_rva - start_rva)]
    for i in range(len(chunk) - 7):
        # mov r/m64,[rip+disp32] and mov r32,[rip+disp32] and lea r64,[rip+disp32]
        b = chunk[i:i + 3]
        if b[0] in (0x48, 0x4c, 0x44, 0x4d) and b[1] in (0x8b, 0x8d) and (chunk[i + 2] & 0xc7) == 0x05:
            disp = struct.unpack_from('<i', chunk, i + 3)[0]
            target = start_rva + i + 7 + disp
            w = where(base + target)
            if w:
                print(f'   {hex(start_rva + i)}: {"lea" if b[1] == 0x8d else "mov"} [rip{disp:+#x}] -> {w}')
