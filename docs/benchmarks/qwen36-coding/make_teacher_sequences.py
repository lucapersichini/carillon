"""The sequences of the teacher-forced check (`docs/benchmarks/qwen36-teacher-forced.py`): for the answers of a ring run that ended in a loop, the prompt the ring was given and the tokens it wrote.

    D:/mesh-moe-scratch/qwen-ref-venv/Scripts/python.exe -I docs/benchmarks/qwen36-coding/make_teacher_sequences.py [--run run-2026-12-07-thinking] [--names default.t06-ttl-store,...]

The prompts come from .local-lab/qwen36/scenarios.json, which must be the file the run was given (its SHA-256 is the one in the run's manifest); the written tokens from the run's committed node0-reduced.json.
Without --names, the answers whose last 2,000 tokens repeat one 20-token run 10 times or more (the loops of PERF-362). Writes .local-lab/qwen36/teacher-sequences.json."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    args = sys.argv[1:]

    def value(flag, default):
        return args[args.index(flag) + 1] if flag in args else default
    run = HERE / value('--run', 'run-2026-12-07-thinking')
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    node0 = json.loads((run / 'node0-reduced.json').read_text(encoding='utf-8'))
    raw = (ROOT / '.local-lab' / 'qwen36' / 'scenarios.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest['scenarios_sha256']:
        raise SystemExit('.local-lab/qwen36/scenarios.json is not the file this run was given')
    prompts = {s['name']: s['prompt'] for s in json.loads(raw)}
    rows = {s['name']: s for s in node0['scenarios']}
    names = value('--names', '').split(',') if '--names' in args else [n for n, s in rows.items() if s['tail_top_20gram_repeats'] >= 10]
    sequences = []
    for name in names:
        s = rows[name]
        if len(prompts[name]) != s['prompt_tokens'] or len(s['tokens']) != s['written'] + 1:     # the node counts as `written` the tokens after the first (the first comes with the prompt's read)
            raise SystemExit('the record of %s does not match its prompt or its length' % name)
        sequences.append(dict(name=name, prompt=prompts[name], written=s['tokens']))
    out = ROOT / '.local-lab' / 'qwen36' / 'teacher-sequences.json'
    data = json.dumps(dict(schema='qwen36-teacher-sequences-v1', run=run.name, scenarios_sha256=manifest['scenarios_sha256'], sequences=sequences)).encode('utf-8')
    out.write_bytes(data)
    print('%d sequences (%s); %d tokens in all; written %s, SHA-256 %s' % (len(sequences), ', '.join(names), sum(len(s['prompt']) + len(s['written']) for s in sequences), out, hashlib.sha256(data).hexdigest()))


if __name__ == '__main__':
    main()
