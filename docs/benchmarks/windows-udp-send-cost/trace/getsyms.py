"""PERF-295: download the public symbol files (kernel and network drivers) of the modules in the trace, from Microsoft's public symbol server, into a local store."""
import re
import subprocess
import pathlib

want = {'ntkrnlmp.pdb', 'tcpip.pdb', 'netio.pdb', 'afd.pdb'}
found = {}
pat = re.compile(r'DbgId/RSDS,\s*\d+,\s*\S+ \(\s*\d+\),\s*(0x[0-9a-f]+),\s*\{([0-9a-f-]+)\},\s*(0x[0-9a-f]+),\s*"([^"]+)"')
with open('lean_dump.txt', encoding='utf-8', errors='replace') as f:
    started = False
    for line in f:
        if not started:
            started = line.startswith('EndHeader')
            continue
        if 'DbgId/RSDS' in line:
            m = pat.search(line)
            if m:
                base, guid, age, name = m.groups()
                name = name.rsplit('\\', 1)[-1].lower()
                if name in want:
                    found.setdefault(name, []).append((base, guid, int(age, 16)))
store = pathlib.Path('symcache')
for name, items in found.items():
    seen = set()
    for base, guid, age in items:
        ident = guid.replace('-', '').upper() + format(age, 'X')
        if (name, ident) in seen:
            continue
        seen.add((name, ident))
        if name == 'ntkrnlmp.pdb' and ident != 'B661C6FE72991D160FE37C48B8BC54701':
            continue  # only the running kernel's file, not the hot-patch image's
        out = store / name / ident / name
        out.parent.mkdir(parents=True, exist_ok=True)
        url = f'https://msdl.microsoft.com/download/symbols/{name}/{ident}/{name}'
        r = subprocess.run(['curl.exe', '-sL', '--max-time', '120', '-o', str(out), '-w', '%{http_code} %{size_download}', url], capture_output=True, text=True)
        print(name, ident, 'base', base, '->', r.stdout.strip(), out.stat().st_size if out.exists() else 0)
