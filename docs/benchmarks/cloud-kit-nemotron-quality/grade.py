"""Reads the answers of the coding quality check from a ring's result files and grades them.
  python grade.py RESULTS_DIR OUT_DIR           decodes every answer (the tokens of node 0; all nodes must agree), writes OUT_DIR/answers/*.txt and the code of every programming answer to OUT_DIR/code.py.txt for READING.
                                                Nothing of the model's is executed.
  python grade.py RESULTS_DIR OUT_DIR --run     after the code has been read: also runs each programming answer's code with its tests in a fresh folder (`python -I`, 20 s) and writes OUT_DIR/grades.json and a table.
The agent's first moves are graded from the text alone (a well-formed call of a right tool whose parameters match)."""
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location('quality_' + name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tasks, make = load('tasks'), load('make_scenarios')

CALL = re.compile(r'<tool_call>\s*<function=([a-z_]+)>(.*?)</function>\s*</tool_call>', re.S)
PARAMETER = re.compile(r'<parameter=([a-z_]+)>\n?(.*?)\n?</parameter>', re.S)


def answer_part(text):
    """What follows the model's reasoning; None while it never ended its reasoning."""
    return text.split('</think>', 1)[1] if '</think>' in text else None


def code_of(text):
    """The last fenced code block of the answer (python or unmarked); None if there is none."""
    part = answer_part(text)
    if part is None:
        return None
    blocks = re.findall(r'```(?:python|py)?[ \t]*\n(.*?)```', part, re.S)
    return blocks[-1] if blocks else None


def grade_call(text, allowed, pattern):
    part = answer_part(text)
    if part is None:
        return False, 'the reasoning never ended'
    found = CALL.search(part)
    if not found:
        return False, 'no well-formed call'
    name, body = found.group(1), found.group(2)
    parameters = dict(PARAMETER.findall(body))
    tool = next((t for t in tasks.TOOLS if t['name'] == name), None)
    if tool is None:
        return False, 'no such tool: ' + name
    if set(parameters) != set(tool['parameters']['required']):
        return False, '%s with parameters %s' % (name, sorted(parameters))
    if name not in allowed:
        return False, 'the wrong first move: ' + name
    if not any(re.search(pattern, value) for value in parameters.values()):
        return False, '%s with other values: %s' % (name, parameters)
    return True, '%s %s' % (name, parameters)


def run(code, tests):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'answer_under_test.py'
        path.write_text(code + '\n\n' + tests + '\n', encoding='utf-8')
        try:
            done = subprocess.run([sys.executable, '-I', str(path)], cwd=folder, capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return False, 'more than 20 s'
        last = (done.stderr.strip().splitlines() or [''])[-1]
        return done.returncode == 0, last[:160]


def main():
    results, out, execute = Path(sys.argv[1]), Path(sys.argv[2]), '--run' in sys.argv[3:]
    files = sorted(results.glob('ring-*-*.json'), key=lambda p: int(p.stem.rsplit('-', 1)[1]))
    nodes = [json.loads(f.read_text(encoding='utf-8')) for f in files]
    print('nodes with a result:', len(nodes))
    by = {}
    for scenario in nodes[0]['scenarios']:
        name = scenario['name']
        agree = all(next((x['tokens'] for x in n['scenarios'] if x['name'] == name), None) == scenario['tokens'] for n in nodes)
        by[name] = dict(scenario, agree=agree)
    print('the nodes agree on every answer:', all(s['agree'] for s in by.values()))
    tk = make.tokenizer()
    (out / 'answers').mkdir(parents=True, exist_ok=True)
    for name, s in by.items():
        s['text'] = tk.decode(s['tokens'], skip_special_tokens=False)
        s['ended'] = bool(s['tokens']) and s['tokens'][-1] == make.END_OF_TURN
        (out / 'answers' / (name + '.txt')).write_text(s['text'], encoding='utf-8')
    listing = []
    for task, _, _ in tasks.CODING:
        for suffix in ('ref', 'q8'):
            s = by.get('q-%s-%s' % (task, suffix))
            if s:
                listing.append('##### %s %s\n%s' % (task, suffix, code_of(s['text']) or '(no code block)'))
    (out / 'code.py.txt').write_text('\n\n'.join(listing), encoding='utf-8')
    grades = {}
    for task, _, tests in tasks.CODING:
        for suffix in ('ref', 'q8'):
            s = by.get('q-%s-%s' % (task, suffix))
            if not s:
                continue
            code = code_of(s['text'])
            passed, why = (None, 'not run') if code is not None else (False, 'no code block' if answer_part(s['text']) is not None else 'the reasoning never ended')
            if code is not None and execute:
                passed, why = run(code, tests)
            grades.setdefault(task, {})[suffix] = dict(passed=passed, why=why, tokens=len(s['tokens']), ended=s['ended'])
    for task, _, allowed, pattern in tasks.AGENT:
        for suffix in ('ref', 'q8'):
            s = by.get('q-%s-%s' % (task, suffix))
            if s:
                passed, why = grade_call(s['text'], allowed, pattern)
                grades.setdefault(task, {})[suffix] = dict(passed=passed, why=why, tokens=len(s['tokens']), ended=s['ended'])
    (out / 'grades.json').write_text(json.dumps(grades, indent=1), encoding='utf-8')
    word = {True: 'pass', False: 'FAIL', None: '-'}
    print('\n%-13s | %-5s %6s | %-5s %6s | why (reference | product)' % ('task', 'ref', 'tokens', 'q8', 'tokens'))
    for task, g in grades.items():
        r, q = g.get('ref'), g.get('q8')
        print('%-13s | %-5s %6s | %-5s %6s | %s | %s' % (task, word[r['passed']] if r else '', r['tokens'] if r else '', word[q['passed']] if q else '', q['tokens'] if q else '', r['why'][:60] if r else '', q['why'][:60] if q else ''))
    for suffix, label in (('ref', 'reference (the model as it is)'), ('q8', 'product (integer stack, 8-bit wire)')):
        code = [g[suffix] for t, g in grades.items() if suffix in g and not t.startswith('agent')]
        agent = [g[suffix] for t, g in grades.items() if suffix in g and t.startswith('agent')]
        print('%s: programming %d of %d passed%s; agent first moves %d of %d' % (
            label, sum(bool(x['passed']) for x in code), len(code), '' if execute else ' (code not run yet)', sum(bool(x['passed']) for x in agent), len(agent)))


if __name__ == '__main__':
    main()
