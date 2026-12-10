"""Looks up, from the package indexes' metadata only (nothing is downloaded), the wheel of each pinned package for CPython 3.13 on Linux x86_64 (the node's Linux has glibc 2.34): name, url, sha256, bytes."""
import json
import re
import sys
import urllib.request

PINS = dict(torch='2.15.0', numpy='2.5.5', regex='2026.11.25', tokenizers='0.23.3', safetensors='0.8.0', PyYAML='6.0.4', MarkupSafe='3.0.4', filelock='4.3.1', httpx2='2.16.2', anyio='4.16.0', idna='3.20',
            typing_extensions='4.16.0', httpcore2='2.16.2', h11='0.16.0', truststore='0.10.5', packaging='26.4', tqdm='4.70.1', sympy='1.14.0', mpmath='1.3.0', Jinja2='3.1.6', huggingface_hub='2.5.0',
            transformers='5.24.1', pip='26.2.2')


def acceptable(filename):
    m = re.fullmatch(r'.+?-.+?(?:-\d[^-]*)?-([^-]+)-([^-]+)-(.+)\.whl', filename)
    if not m:
        return None
    py, abi, plat = m.groups()
    if plat == 'any':
        return 1 if py in ('py3', 'py2.py3', 'py3.py2') or py.startswith('py3') else None
    if 'musllinux' in plat or 'x86_64' not in plat or 'manylinux' not in plat:
        return None
    if (py == 'cp313' and abi == 'cp313') or (abi == 'abi3' and py.startswith('cp3') and int(py[3:]) <= 13):
        return 2
    return None


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'mesh-moe-kit-lookup/1'}), timeout=60) as r:
        return r.read()


out, bad = [], []
for name, version in PINS.items():
    data = json.loads(get('https://pypi.org/pypi/%s/%s/json' % (name, version)))
    options = [(acceptable(u['filename']), u) for u in data['urls'] if u['packagetype'] == 'bdist_wheel' and acceptable(u['filename'])]
    if not options:
        bad.append(name)
        continue
    options.sort(key=lambda o: (-o[0], o[1]['filename']))
    best = [o[1] for o in options if o[0] == options[0][0]]
    # for the binary wheels with several manylinux names, the lowest glibc tag first (the node's glibc is 2.34)
    u = best[0]
    out.append(dict(name=u['filename'], url=u['url'], sha256=u['digests']['sha256'], bytes=u['size'], kind='wheel', options=[b['filename'] for b in best]))
for e in out:
    print(e['name'], e['bytes'], e['url'][:60], '| options:', len(e['options']))
print('NO WHEEL FOR', bad)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
