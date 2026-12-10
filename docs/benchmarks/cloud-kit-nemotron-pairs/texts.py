"""Writes pairs-texts.safetensors: the two texts of the pair screening as token lists (`text.0`, `text.1`, I32), windows of the pinned corpus (`census-corpus.txt`: text and code of this repository) through Lightning's own
`tokenizer.json`, 1,024 tokens each (`nemotron-check --tokens` takes the first N of each). Run from the repository root with the Python that has `tokenizers`: .local-lab/cloud-tools/Scripts/python.exe .local-lab/nemotron-pairs/texts.py"""
import hashlib
import json
from pathlib import Path
import struct

from tokenizers import Tokenizer

TOKENS = 1024
base = Path('.local-lab/nemotron-pairs')
tk = Tokenizer.from_file('.local-lab/nemotron-lightning/tokenizer/tokenizer.json')
text = Path('cloud-pilot/full_checkpoint/census-corpus.txt').read_text(encoding='utf-8', errors='replace')
ids = tk.encode(text).ids
assert len(ids) >= 3 * TOKENS, len(ids)
# two windows far apart in the corpus (the corpus is prose first and code after: one of each kind)
starts = [0, len(ids) // 2]
texts = [ids[s:s + TOKENS] for s in starts]
assert all(len(t) == TOKENS for t in texts)
header, data, offset = {}, b'', 0
for i, t in enumerate(texts):
    raw = struct.pack('<%di' % len(t), *t)
    header['text.%d' % i] = dict(dtype='I32', shape=[len(t)], data_offsets=[offset, offset + len(raw)])
    data += raw; offset += len(raw)
head = json.dumps(header, separators=(',', ':')).encode()
head += b' ' * (-len(head) % 8)
blob = struct.pack('<Q', len(head)) + head + data
(base / 'pairs-texts.safetensors').write_bytes(blob)
print('pairs-texts.safetensors', len(blob), 'bytes, sha256', hashlib.sha256(blob).hexdigest(), 'corpus tokens', len(ids), 'windows at', starts)
print('first tokens of each:', [t[:6] for t in texts])
print('text.0 starts:', repr(tk.decode(texts[0][:12])), '| text.1 starts:', repr(tk.decode(texts[1][:12])))
