"""Scores the ring's answers to the coding tasks (roadmap R7): decodes each scenario's tokens with the model's tokenizer, takes the solution out of the answer and runs it against the task's hidden
checks IN THE WSL SANDBOX (sandbox.sh). Running code the model wrote needs the owner's yes each time: without `--run-model-code` nothing is run, and the answers are only written out to be read.

    D:/mesh-moe-scratch/qwen-ref-venv/Scripts/python.exe -I docs/benchmarks/qwen36-coding/score.py NODE0_RESULT.json [--manifest FILE] [--answers DIR] [--out FILE] [--run-model-code]

NODE0_RESULT.json is node 0's result of the ring run (`scenarios`: a `name`, the written `tokens`, `stopped`, `tokens_per_second`); the manifest is the one make_scenarios.py wrote for that run
(default .local-lab/qwen36-coding/scenarios-manifest.json). A task passes when the answer has a fenced code block and that code passes every hidden check within the time limit. An answer that
reached the token limit without the end token is reported as cut (`stopped` false), and scored all the same."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import harness  # noqa: E402

END_THINK = 248069        # `</think>` in the pinned tokenizer (an added token, not a special one: it stays in the decoded text)


def main():
    args = sys.argv[1:]
    if not args or args[0].startswith('--'):
        raise SystemExit(__doc__)

    def value(flag, default):
        return args[args.index(flag) + 1] if flag in args else default
    node0 = json.loads(Path(args[0]).read_text(encoding='utf-8'))
    manifest = json.loads(Path(value('--manifest', ROOT / '.local-lab' / 'qwen36-coding' / 'scenarios-manifest.json')).read_text(encoding='utf-8'))
    answers_dir = Path(value('--answers', ROOT / '.local-lab' / 'qwen36-coding' / 'answers'))
    out = value('--out', None)
    run = '--run-model-code' in args
    tasks = {t.ID: t for t in harness.load_tasks()}
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(ROOT / '.local-lab' / 'qwen36' / 'download' / 'tokenizer.json'))
    results = {s['name']: s for s in node0['scenarios']}
    answers_dir.mkdir(parents=True, exist_ok=True)
    rows, jobs = [], []
    for e in manifest['entries']:
        task = tasks[e['task']]
        if hashlib.sha256(task.PATH.read_bytes()).hexdigest() != e['task_sha256']:
            raise SystemExit('%s changed since the scenarios were made' % e['task'])
        r = results.get(e['scenario'])
        row = dict(scenario=e['scenario'], task=e['task'], tier=e['tier'], variant=e['variant'], prompt_tokens=e['prompt_tokens'])
        if r is None:
            row.update(passed=False, error='no result for this scenario')
            rows.append(row)
            continue
        ids = [t for t in r['tokens'] if t not in manifest['stop']]
        text = tokenizer.decode(ids, skip_special_tokens=True)
        (answers_dir / (e['scenario'] + '.md')).write_text(text, encoding='utf-8')
        thinking = e.get('think', manifest.get('think'))
        finished = not thinking or END_THINK in r['tokens']          # with thinking on, only what follows the end of the thinking is the answer
        code = harness.extract_code(text, task.ENTRY) if finished else None
        row.update(written=len(r['tokens']), stopped=r.get('stopped'), tokens_per_second=r.get('tokens_per_second'), code_found=code is not None,
                   answer_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest())
        if thinking:
            row.update(thinking_finished=finished, thinking_tokens=r['tokens'].index(END_THINK) if finished else len(r['tokens']))
        if not finished:
            row.update(passed=False, error='the thinking did not end within the token limit')
        elif code is None:
            row.update(passed=False, error='no fenced code block in the answer')
        else:
            (answers_dir / (e['scenario'] + '.py')).write_text(code, encoding='utf-8')
            jobs.append((e['scenario'], task, code))
        rows.append(row)
    if not run:
        print('%d answers written to %s; %d have code to run. Nothing was run: the owner must say yes first, then add --run-model-code.' % (len(rows), answers_dir, len(jobs)))
        return
    ran = harness.run_many(jobs)
    for row in rows:
        if row['scenario'] in ran:
            r = ran[row['scenario']]
            row.update(passed=bool(r['ok']), error=r.get('error'), exit=r.get('exit'))
    summary = {}
    for variant in manifest['variants']:
        mine = [r for r in rows if r['variant'] == variant]
        summary[variant] = dict(passed=sum(r['passed'] for r in mine), tasks=len(mine), cut=sum(r.get('stopped') is False for r in mine),
                                no_code=sum(r.get('code_found') is False for r in mine), thinking_unfinished=sum(r.get('thinking_finished') is False for r in mine),
                                by_tier={str(k): '%d/%d' % (sum(r['passed'] for r in mine if r['tier'] == k), sum(r['tier'] == k for r in mine)) for k in (1, 2, 3, 4)})
    # the same task in two variants: the same answer or not
    pairs = {}
    if len(manifest['variants']) > 1:
        by = {(r['task'], r['variant']): r for r in rows}
        first = manifest['variants'][0]
        for other in manifest['variants'][1:]:
            same = [t for t in {r['task'] for r in rows} if by.get((t, first), {}).get('answer_sha256') and by[(t, first)].get('answer_sha256') == by.get((t, other), {}).get('answer_sha256')]
            pairs['%s=%s' % (first, other)] = dict(same_answer=len(same))
    report = dict(schema='qwen36-coding-score-v1', summary=summary, pairs=pairs, think=manifest.get('think'), tokens=manifest.get('tokens'), scenarios_sha256=manifest.get('scenarios_sha256'), rows=rows)
    for r in rows:
        print('%-5s %-34s %-4s %s' % ('PASS' if r['passed'] else 'fail', r['scenario'], '' if r.get('stopped', True) else 'CUT', r.get('error') or ''))
    print(json.dumps(dict(summary=summary, pairs=pairs), indent=1))
    if out:
        Path(out).write_text(json.dumps(report, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
