"""Writes .local-lab/nemotron-wire/pairs-texts.safetensors: FOUR texts of the wire quality run as token lists (`text.0` to `text.3`, I32), windows of the pinned corpus (`census-corpus.txt`) through the Nano's own `tokenizer.json`, 1,024 tokens
each. The first two are the windows of the Nano pairs kit (at 25 and 75 percent of the corpus: PERF-235 measured the integer stack alone on them), the other two are new (at 12.5 and 62.5 percent) and tighten the standard error of what a wire
adds. Run from the repository root with the Python that has `tokenizers`: .local-lab/cloud-tools/Scripts/python.exe .local-lab/nemotron-wire/texts4.py (a copy of this file)."""
import hashlib
import json
from pathlib import Path
import struct

from tokenizers import Tokenizer

TOKENS = 1024
base = Path('.local-lab/nemotron-wire')
tk = Tokenizer.from_file('.local-lab/nemotron-nano/tokenizer/tokenizer.json')
ids = tk.encode(Path('cloud-pilot/full_checkpoint/census-corpus.txt').read_text(encoding='utf-8', errors='replace')).ids
n = len(ids)
assert n >= 3 * TOKENS, n
starts = [n // 4, 3 * n // 4, n // 8, 5 * n // 8]
texts = [ids[s:s + TOKENS] for s in starts]
assert all(len(t) == TOKENS for t in texts)
header, data, offset = {}, b'', 0
for i, t in enumerate(texts):
    raw = struct.pack('<%di' % len(t), *t)
    header['text.%d' % i] = dict(dtype='I32', shape=[len(t)], data_offsets=[offset, offset + len(raw)])
    data += raw
    offset += len(raw)
head = json.dumps(header, separators=(',', ':')).encode()
head += b' ' * (-len(head) % 8)
blob = struct.pack('<Q', len(head)) + head + data
(base / 'pairs-texts.safetensors').write_bytes(blob)
print('pairs-texts.safetensors', len(blob), 'bytes, sha256', hashlib.sha256(blob).hexdigest(), 'corpus tokens', n, 'windows at', starts)
for i, t in enumerate(texts):
    print('text.%d starts:' % i, repr(tk.decode(t[:12])))
