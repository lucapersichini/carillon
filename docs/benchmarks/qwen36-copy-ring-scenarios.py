"""PERF-343 on the ring of 16 at an emulated 1 Gbit/s (4-bit wire): drafts copied from the text already read against the draft head alone, one writer, on real tasks of a coding agent made with the model's own
tokenizer and chat template: two files rewritten whole with a change, an edit asked as a tool call (without and with the reasoning), a longer file rewritten (its first 800 tokens), an explanation of a file, new
code, a commit message from a diff. Head alone ("copy_drafts" false: the program's default when it ran, PERF-344; copies are on since PERF-345) against copies of at most 7 after 6 matching tokens, and on two prompts also at most 3 and 15; every way twice with the order mirrored where
it repeats. A chat first (the rounds timed once, the choices hold) and last. Reads scenarios-first.json (the gigabit settings and the chat) and download/; writes scenarios.json and copy-prompts.json.
Run from the repository root, with a Python that has transformers, as the local copy .local-lab/qwen36/make_copy_scenarios.py"""
import hashlib
import json
from pathlib import Path
import subprocess

from transformers import AutoTokenizer

base = Path('.local-lab/qwen36')
TOKENIZER_SHA256 = '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'
directory = base / 'download'
assert hashlib.sha256((directory / 'tokenizer.json').read_bytes()).hexdigest() == TOKENIZER_SHA256, 'download/tokenizer.json is not the pinned one'
tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
eos = first['default-chatcode']['stop']
read = lambda p: Path(p).read_text(encoding='utf-8')
fenced = lambda path, lang: 'Here is the file `%s`:\n\n```%s\n%s```\n\n' % (Path(path).name, lang, read(path))


def chat(question, think=False, tools=None):
    return list(tokenizer.apply_chat_template([dict(role='user', content=question)], tools=tools, add_generation_prompt=True, enable_thinking=think, tokenize=True, return_dict=False))


EDIT = [dict(type='function', function=dict(name='edit', description='Replace one exact piece of a file with another.', parameters=dict(
    type='object', properties=dict(path=dict(type='string'), old_text=dict(type='string'), new_text=dict(type='string')), required=['path', 'old_text', 'new_text'])))]
A, B, S, L = ('cloud-pilot/full_checkpoint/power.py', 'crates/mesh-engine/examples/stream-read-bench.rs', 'docs/benchmarks/cloud-kit-qwen36/summarize.py', 'crates/mesh-engine/src/cores.rs')
diff = subprocess.check_output(['git', 'show', 'c8b74b4', '--format=', '-U3', '--', 'apps/mesh-peer/src/udp_exchange.rs', 'apps/mesh-peer/src/udp_link.rs', 'crates/mesh-engine/src/allreduce.rs'], text=True, encoding='utf-8')
edit_question = fenced(S, 'python') + 'Make the `ring` function also print how many tokens each scenario wrote. Use the edit tool.'
prompts = {
    'rewrite-a': chat(fenced(A, 'python') + 'Add a short docstring to every class and function and write the reason string in English. Keep everything else exactly as it is. Reply with the complete updated file in one code block and nothing else.'),
    'rewrite-b': chat(fenced(B, 'rust') + 'Change the program so that for every thread count it also prints the median pass, not only the best. Reply with the complete updated file in one code block and nothing else.'),
    'edit': chat(edit_question, tools=EDIT),
    'edit-think': chat(edit_question, think=True, tools=EDIT),
    'long': chat(fenced(L, 'rust') + 'Add a doc comment above every item that has none. Keep all code exactly as it is. Reply with the complete updated file in one code block and nothing else.'),
    'explain': chat(fenced(B, 'rust') + 'In your own words, explain what this program measures and name one thing that could make its numbers wrong. Do not quote the code.'),
    'new': list(first['default-chatcode']['prompt']),
    'commit': chat('Here is a diff:\n\n```diff\n%s```\n\nWrite a commit message for it: a title line and a short body.' % diff),
}
TOKENS = dict([('rewrite-a', 1100), ('rewrite-b', 1100), ('edit', 500), ('edit-think', 700), ('long', 800), ('explain', 300), ('new', 256), ('commit', 220)])
WAYS = dict(head=None, c3=[6, 3], c7=[6, 7], c15=[6, 15])
ORDER = [('rewrite-a', 'head c7 c3 c15 c15 c3 c7 head'), ('rewrite-b', 'head c7 c7 head'), ('edit', 'head c7 c7 head'), ('edit-think', 'head c7'), ('long', 'head c7 c15 c15 c7 head'),
         ('explain', 'head c7 c7 head'), ('new', 'head c7 c7 head'), ('commit', 'head c7')]


def one(name, prompt, tokens, way='head', **more):
    return dict(name=name, prompt=prompt, tokens=tokens, stop=eos, certainty=True, wire='int4', copy_drafts=WAYS[way] or False, **gigabit, **more)


chat_prompt = list(first['default-chatcode']['prompt'])
scenarios = [dict(name='warm-up', prompt=chat_prompt, tokens=32, copy_drafts=False), one('chat-first', chat_prompt, 128, time_rounds=True)]
for task, ways in ORDER:
    seen = {}
    for way in ways.split():
        seen[way] = seen.get(way, 0) + 1
        scenarios.append(one('%s-%s-%d' % (task, way, seen[way]), prompts[task], TOKENS[task], way))
scenarios.append(one('chat-last', chat_prompt, 128))
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
(base / 'copy-prompts.json').write_text(json.dumps({k: len(v) for k, v in prompts.items()}), encoding='utf-8')
print(len(scenarios), 'scenarios; prompt tokens', {k: len(v) for k, v in prompts.items()}, 'cap of tokens written', sum(s['tokens'] for s in scenarios))
