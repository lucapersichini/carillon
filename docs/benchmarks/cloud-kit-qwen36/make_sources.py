"""The sources manifest of the pinned checkpoint for the stack's download function: every shard with the Hub's LFS SHA-256, and config.json with the SHA-256 of the copy in this kit's download/ folder.
Reads only the Hub's file listing (metadata). `--draft` writes a stand-in config.json hash to the kit's folder, for the offline rehearsal.
Run from the repository root: python .local-lab/qwen36/make_sources.py [--draft]"""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, '.local-lab/qwen36'); import plan

base = Path('.local-lab/qwen36')
draft = '--draft' in sys.argv
url = 'https://huggingface.co/api/models/%s/tree/%s' % (plan.MODEL, plan.REVISION)
with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'generic-client/1'}), timeout=60) as response:
    listing = {f['path']: f for f in json.load(response)}
resolve = 'https://huggingface.co/%s/resolve/%s/' % (plan.MODEL, plan.REVISION)
files = [dict(name=name, url=resolve + name, sha256=f['lfs']['oid'], bytes=f['size'], kind='checkpoint') for name, f in sorted(listing.items()) if name.endswith('.safetensors')]
assert len(files) == 26 and sum(f['bytes'] for f in files) == 71_903_776_776, 'the shards of the revision are not the ones planned'
size = listing['config.json']['size']
if draft:
    digest = '0' * 64
else:
    data = (base / 'download' / 'config.json').read_bytes()
    # the listing's git object id of a small file is the SHA-1 of "blob <size>\0<content>": the local copy is checked against it
    assert len(data) == size and hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest() == listing['config.json']['oid'], 'download/config.json is not the revision\'s'
    digest = hashlib.sha256(data).hexdigest()
files.append(dict(name='config.json', url=resolve + 'config.json', sha256=digest, bytes=size, kind='checkpoint'))
manifest = dict(schema='mesh-cloud-sources-v1', model=plan.MODEL, revision=plan.REVISION, license='apache-2.0', aggregate_limit_bytes=72_000_000_000, files=files)
sys.path.insert(0, 'cloud-pilot/full_checkpoint')
from download_bridge import validate_sources
validate_sources(manifest)
target = base / 'sources-draft.json' if draft else Path('cloud-pilot/full_checkpoint') / plan.SOURCES
target.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
print('written', target, len(files), 'files', sum(f['bytes'] for f in files), 'bytes')
