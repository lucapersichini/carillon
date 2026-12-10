"""PERF-295: name the functions where the sending thread's time is, with the public symbols of the kernel and the network drivers (dbghelp, local store only)."""
import ctypes
import ctypes.wintypes as wt
import pickle
import re
import collections
import pathlib

dbg = ctypes.WinDLL('dbghelp.dll')
dbg.SymInitialize.argtypes = [wt.HANDLE, ctypes.c_char_p, wt.BOOL]
dbg.SymLoadModuleEx.argtypes = [wt.HANDLE, wt.HANDLE, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64, wt.DWORD, ctypes.c_void_p, wt.DWORD]
dbg.SymLoadModuleEx.restype = ctypes.c_uint64
dbg.SymFromAddr.argtypes = [wt.HANDLE, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
dbg.SymSetOptions.argtypes = [wt.DWORD]
H = wt.HANDLE(0x1234)


class SYMBOL_INFO(ctypes.Structure):
    _fields_ = [('SizeOfStruct', ctypes.c_ulong), ('TypeIndex', ctypes.c_ulong), ('Reserved', ctypes.c_uint64 * 2), ('Index', ctypes.c_ulong), ('Size', ctypes.c_ulong), ('ModBase', ctypes.c_uint64), ('Flags', ctypes.c_ulong), ('Value', ctypes.c_uint64), ('Address', ctypes.c_uint64), ('Register', ctypes.c_ulong), ('Scope', ctypes.c_ulong), ('Tag', ctypes.c_ulong), ('NameLen', ctypes.c_ulong), ('MaxNameLen', ctypes.c_ulong), ('Name', ctypes.c_char * 1)]


MAXN = 400
buf = ctypes.create_string_buffer(ctypes.sizeof(SYMBOL_INFO) + MAXN)
sym = ctypes.cast(buf, ctypes.POINTER(SYMBOL_INFO))
sym.contents.SizeOfStruct = ctypes.sizeof(SYMBOL_INFO)
sym.contents.MaxNameLen = MAXN
dbg.SymSetOptions(0x2 | 0x4 | 0x10000 | 0x80000000 & 0)  # UNDNAME | DEFERRED_LOADS | NO_PROMPTS-like; no server is configured, so nothing is fetched
assert dbg.SymInitialize(H, rb'symcache', False)

# modules of the trace: base, end, path
mods = []
pat = re.compile(r'^\s*I-DCEnd,\s*\d+,\s*\S+ \(\s*\d+\),\s*(0x[0-9a-f]+),\s*(0x[0-9a-f]+),.*?"([^"]+)"')
with open('lean_dump.txt', encoding='utf-8', errors='replace') as f:
    started = False
    for line in f:
        if not started:
            started = line.startswith('EndHeader')
            continue
        if 'I-DCEnd' in line:
            m = pat.match(line)
            if m:
                mods.append((int(m.group(1), 16), int(m.group(2), 16), m.group(3)))
loaded = []
for base, end, path in mods:
    n = path.rsplit('\\', 1)[-1].lower()
    if n in ('ntoskrnl.exe', 'tcpip.sys', 'netio.sys', 'afd.sys') or n in ('ntkrnlmp_hotpatch.exe', 'tcpip_hotpatch.sys', 'netio_hotpatch.sys', 'afd_hotpatch.sys'):
        r = dbg.SymLoadModuleEx(H, None, path.encode(), None, base, end - base, None, 0)
        loaded.append((base, end, n, bool(r)))
print('loaded:', [(hex(b), n, ok) for b, e, n, ok in loaded])
mods_sorted = sorted(mods)
cache = {}


def where(addr):
    if addr in cache:
        return cache[addr]
    disp = ctypes.c_uint64(0)
    if dbg.SymFromAddr(H, addr, ctypes.byref(disp), buf):
        res = f'{sym.contents.Name.decode() if False else ctypes.string_at(ctypes.addressof(sym.contents) + SYMBOL_INFO.Name.offset, sym.contents.NameLen).decode()}+{disp.value:#x}'
    else:
        res = None
    cache[addr] = res
    return res


def module_of(addr):
    for b, e, p in mods_sorted:
        if b <= addr < e:
            return p.rsplit('\\', 1)[-1]
    return '?'


def label(frame_text):
    """frame_text: 'module!0xaddr' as the dump prints it"""
    m = re.match(r'(.+)!(0x[0-9a-f]+)$', frame_text)
    if not m:
        return frame_text
    a = int(m.group(2), 16)
    w = where(a)
    return f'{m.group(1)}!{w}' if w else frame_text


if __name__ == '__main__':
    samples = pickle.load(open('samples.pkl', 'rb'))
    for proc in ('tr_loop.exe', 'tr_gw.exe'):
        ss = [s for s in samples if s['proc'] == proc]
        sender = collections.Counter(s['tid'] for s in ss).most_common(1)[0][0]
        mine = [s for s in ss if s['tid'] == sender]
        n = len(mine)
        leaf = collections.Counter(label(s['leaf']).split('+')[0] for s in mine)
        print(f'\n===== {proc}: where the CPU was (leaf function), % of the {n} samples of the sending thread')
        for k, c in leaf.most_common(22):
            print(f'  {c / n * 100:5.1f} %  {k}')
        # for the biggest leaf functions: who calls them (the first 3 frames outward, named)
        for k, c in leaf.most_common(3):
            chains = collections.Counter()
            for s in mine:
                if label(s['leaf']).split('+')[0] != k:
                    continue
                fr = [label(x).split('+')[0] for x in s['frames'][1:7]]
                chains[' <- '.join(fr)] += 1
            print(f'  callers of {k} (leaf first goes outward):')
            for ch, cc in chains.most_common(5):
                print(f'     {cc / c * 100:5.1f} %  {ch}')
