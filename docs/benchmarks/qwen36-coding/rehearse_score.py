"""Rehearses the scoring path of the coding check with no model: a node-0 result made up from the tasks' OWN reference solutions and mutants (written by us, not by a model), put through the
model's tokenizer the way the ring writes tokens, then score.py on it. What must come out: every reference answer passes, every mutant answer fails, an answer without a code block fails as
"no code", and an answer cut at the token limit is reported as cut.

    D:/mesh-moe-scratch/qwen-ref-venv/Scripts/python.exe -I docs/benchmarks/qwen36-coding/rehearse_score.py

Writes its own manifest and result under .local-lab/qwen36-coding/rehearsal/ (it does not touch the run's manifest). Exit status 0 only when every expectation holds."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import harness  # noqa: E402

STOP = [248046, 248044]


def main():
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(ROOT / '.local-lab' / 'qwen36' / 'download' / 'tokenizer.json'))
    folder = ROOT / '.local-lab' / 'qwen36-coding' / 'rehearsal'
    folder.mkdir(parents=True, exist_ok=True)
    entries, scenarios, expect = [], [], {}
    for i, t in enumerate(harness.load_tasks()):
        for kind, source in [('ref', t.REFERENCE), ('mut', t.MUTANTS[0])]:
            name = '%s.%s' % (kind, t.ID)
            text = 'Here is the solution.\n\n```python\n%s\n```\n\nIt handles the edge cases.' % source.strip('\n')
            cut = kind == 'ref' and i % 7 == 3          # some answers end at the token limit: no end token (scored all the same)
            ids = tokenizer.encode(text, add_special_tokens=False).ids + ([] if cut else [STOP[0]])
            scenarios.append(dict(name=name, tokens=ids, stopped=not cut, tokens_per_second=1.0))
            entries.append(dict(scenario=name, task=t.ID, tier=t.TIER, variant=kind, prompt_tokens=0, think=False, task_sha256=hashlib.sha256(t.PATH.read_bytes()).hexdigest()))
            expect[name] = (kind == 'ref', cut)
        if i % 9 == 4:                                   # an answer with no code block at all
            name = 'nocode.%s' % t.ID
            ids = tokenizer.encode('I would solve it with a loop over the input.', add_special_tokens=False).ids + [STOP[0]]
            scenarios.append(dict(name=name, tokens=ids, stopped=True, tokens_per_second=1.0))
            entries.append(dict(scenario=name, task=t.ID, tier=t.TIER, variant='nocode', prompt_tokens=0, think=False, task_sha256=hashlib.sha256(t.PATH.read_bytes()).hexdigest()))
            expect[name] = (False, False)
        if i % 9 == 7:                                   # thinking on: a wrong draft inside the thinking, the right code after it; and a thinking that never ends
            for kind, text, cut, passes in [
                    ('think', 'A first try:\n```python\n%s\n```\nNo, that misses a case.\n</think>\n\n```python\n%s\n```' % (t.MUTANTS[0].strip('\n'), t.REFERENCE.strip('\n')), False, True),
                    ('thinkcut', 'Draft:\n```python\n%s\n```\nLet me check it again' % t.REFERENCE.strip('\n'), True, False)]:
                name = '%s.%s' % (kind, t.ID)
                ids = tokenizer.encode(text, add_special_tokens=False).ids + ([] if cut else [STOP[0]])
                scenarios.append(dict(name=name, tokens=ids, stopped=not cut, tokens_per_second=1.0))
                entries.append(dict(scenario=name, task=t.ID, tier=t.TIER, variant=kind, prompt_tokens=0, think=True, task_sha256=hashlib.sha256(t.PATH.read_bytes()).hexdigest()))
                expect[name] = (passes, cut)
    manifest = dict(scenarios_sha256='rehearsal', tokens=2048, think=False, variants=['ref', 'mut', 'nocode', 'think', 'thinkcut'], stop=STOP, entries=entries)
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    (folder / 'node0.json').write_text(json.dumps(dict(scenarios=scenarios)), encoding='utf-8')
    out = folder / 'score.json'
    subprocess.run([sys.executable, '-I', str(HERE / 'score.py'), str(folder / 'node0.json'), '--manifest', str(folder / 'manifest.json'), '--answers', str(folder / 'answers'),
                    '--out', str(out), '--run-model-code'], check=True, stdout=subprocess.DEVNULL)
    rows = {r['scenario']: r for r in json.loads(out.read_text(encoding='utf-8'))['rows']}
    wrong = []
    for name, (passes, cut) in expect.items():
        r = rows[name]
        if r['passed'] != passes or (r.get('stopped') is False) != cut:
            wrong.append((name, r.get('passed'), r.get('stopped'), r.get('error')))
        if name.startswith('nocode.') and r.get('error') != 'no fenced code block in the answer':
            wrong.append((name, 'error', r.get('error')))
        if name.startswith('thinkcut.') and r.get('error') != 'the thinking did not end within the token limit':
            wrong.append((name, 'error', r.get('error')))
    print('%d answers; expectations not met: %d' % (len(expect), len(wrong)))
    for w in wrong:
        print('  ', w)
    sys.exit(1 if wrong else 0)


if __name__ == '__main__':
    main()
