"""PERF-346 on the ring of 16 at an emulated 1 Gbit/s (4-bit wire), one writer, drafts on, tasks of a coding agent made with the model's own tokenizer and chat template. Three tasks whose answers repeat a shape
with different values, where copies miss (test data as JSON, a table of primes, a series of tests), and two of PERF-344's tasks (a file rewritten, an edit asked as a tool call): the draft head alone
("copy_drafts" false), copies as the program does by default (6 matching, 7 at most, with the brake) and copies without the brake ("copy_brake" false). Then a file rewritten after a long read (about 16,000 and
32,000 tokens: the file, then other files of the repository), the head alone against the default. A chat first (the rounds timed once, the choices hold) and last. Reads scenarios-first.json (the gigabit
settings and the chat) and download/; writes scenarios.json and brake-prompts.json. Run from the repository root, with a Python that has transformers, as the local copy .local-lab/qwen36/make_brake_scenarios.py;
--no-32k leaves the longer read out."""
import hashlib
import json
from pathlib import Path
import sys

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
A, S = 'cloud-pilot/full_checkpoint/power.py', 'docs/benchmarks/cloud-kit-qwen36/summarize.py'
REWRITE = 'Add a short docstring to every class and function and write the reason string in English. Keep everything else exactly as it is. Reply with the complete updated file in one code block and nothing else.'
prompts = {
    'records': chat('Write a test fixture: a JSON array of 30 users, each an object with the fields id (1 to 30), name, email (the first name in lower case at example.com), age (between 20 and 65), city and active (true or false), with varied values. Reply with the JSON only.'),
    'table': chat('Write a Markdown table of the first 40 prime numbers with the columns n, prime, square and cube. Reply with the table only.'),
    'cases': chat('Here is a function:\n\n```python\ndef add(a, b):\n    return a + b\n```\n\nWrite 25 pytest tests for it, each a separate function named test_add_1 to test_add_25, with different integer arguments and the expected result. Reply with the code only.'),
    'rewrite': chat(fenced(A, 'python') + REWRITE),
    'edit': chat(fenced(S, 'python') + 'Make the `ring` function also print how many tokens each scenario wrote. Use the edit tool.', tools=EDIT),
}
FILLER = ['crates/mesh-engine/src/%s.rs' % n for n in ('prefill', 'fine', 'lowrank', 'overlapped', 'linear', 'rowkernels', 'relu2', 'hybrid_emulator')]
filler = ''.join(read(p) for p in FILLER).splitlines(keepends=True)
long_question = lambda lines: chat(fenced(A, 'python') + 'Other source files of the project, for reference:\n\n```rust\n%s```\n\nNow back to `power.py`. %s' % (''.join(filler[:lines]), REWRITE))
for name, target in (('long16', 16000), ('long32', 32000)):
    low, high = 0, len(filler)
    while low < high:  # the most lines of the other files that stay within the target
        middle = (low + high + 1) // 2
        low, high = (middle, high) if len(long_question(middle)) <= target else (low, middle - 1)
    prompts[name] = long_question(low)
    assert target - 200 <= len(prompts[name]) <= target, (name, len(prompts[name]))
TOKENS = dict(records=600, table=600, cases=500, rewrite=900, edit=500, long16=600, long32=600)
WAYS = dict(head=dict(copy_drafts=False), brake=dict(copy_drafts=[6, 7]), nobrake=dict(copy_drafts=[6, 7], copy_brake=False))
ORDER = [(task, 'head brake nobrake nobrake brake head') for task in ('records', 'table', 'cases')]
ORDER += [('rewrite', 'head brake nobrake'), ('edit', 'nobrake brake head'), ('long16', 'head brake brake head')]
if '--no-32k' not in sys.argv:
    ORDER.append(('long32', 'brake head'))


def one(name, prompt, tokens, way='head', **more):
    return dict(name=name, prompt=prompt, tokens=tokens, stop=eos, certainty=True, wire='int4', **WAYS[way], **gigabit, **more)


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
(base / 'brake-prompts.json').write_text(json.dumps({k: len(v) for k, v in prompts.items()}), encoding='utf-8')
read_tokens = sum(len(s['prompt']) for s in scenarios)
print(len(scenarios), 'scenarios; prompt tokens', {k: len(v) for k, v in prompts.items()}, 'read in all', read_tokens, 'cap of tokens written', sum(s['tokens'] for s in scenarios))
