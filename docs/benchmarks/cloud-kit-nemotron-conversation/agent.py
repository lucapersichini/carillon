"""A SMALL CODING AGENT for the check of Nemotron 3 Nano on a ring that keeps a conversation (2026-11-27): several steps, tools, and only the new text read at each.

Nothing here runs a command or the model's code: the repositories are dictionaries of text, the tools read and change those dictionaries, `run_command` answers only a test run, whose outcome is worked out by READING the files,
and every task is graded by reading them (`ast.parse`, never executed).

`run(ask, tokenizer, out, ...)`: `ask(request) -> (tokens, last_line)` is the ring (node 0's requests: see the kit's README). First the three programming tasks the one-shot check left unfinished (each from an empty
conversation, a larger budget); then the agent's instructions and tools are read once and saved (`mark`), and every task starts from that point (`back`).
Writes OUT/transcript.json (every step: tokens read and written, the times, the text, the tool calls and their answers, the grade)."""
import ast
import importlib.util
import json
import re
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUALITY = HERE.parent / 'cloud-kit-nemotron-quality'


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make = _load(QUALITY / 'make_scenarios.py', 'quality_make')
quality = make.tasks

END_OF_TURN = make.END_OF_TURN
STEP_TOKENS = 2048
CODING_TOKENS = 2400            # twice the one-shot check's budget; the cloud's answer of a request must fit 24,000 characters (about 8 a token)
MOST_STEPS = 12
OUTPUT_CHARS = 4000
UNFINISHED = ('duration', 'wrap', 'calculator')

SYSTEM = quality.SYSTEM + ' The tests are run with "pytest". When the task is done, answer in a few words without calling a tool.'


# ---------------------------------------------------------------- the repositories and their tasks

def parses(repo, *paths):
    for path in paths:
        try:
            ast.parse(repo.get(path, ''))
        except SyntaxError as error:
            return 'syntax error in %s: %s' % (path, error.msg)
        if path not in repo:
            return 'missing file ' + path
    return None


def names_used(source):
    return {n.id for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Attribute)}


def grade_port(repo, answer):
    return ('8443' in answer, 'the answer does not name 8443' if '8443' not in answer else 'named 8443')


def grade_rename(repo, answer):
    py = [p for p in repo if p.endswith('.py')]
    broken = parses(repo, *py)
    if broken:
        return False, broken
    left = [p for p in py if re.search(r'\bfetch_all\b', repo[p])]
    if left:
        return False, 'fetch_all is still in ' + ', '.join(left)
    if not re.search(r'def fetch_every\b', repo['shop/store.py']):
        return False, 'fetch_every is not defined in shop/store.py'
    missing = [p for p in ('shop/report.py', 'tests/test_store.py') if 'fetch_every' not in repo[p]]
    return (not missing, 'not used in ' + ', '.join(missing) if missing else 'renamed everywhere')


def grade_retries(repo, answer):
    broken = parses(repo, 'core/net.py')
    if broken:
        return False, broken
    for node in ast.walk(ast.parse(repo['core/net.py'])):
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'MAX_RETRIES' for t in node.targets):
            value = getattr(node.value, 'value', None)
            return value == 5, 'MAX_RETRIES is %r' % value
    return False, 'MAX_RETRIES is not assigned in core/net.py'


def grade_email(repo, answer):
    broken = parses(repo, 'users/model.py')
    if broken:
        return False, broken
    tree = ast.parse(repo['users/model.py'])
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'User'), None)
    field = cls and next((n for n in cls.body if isinstance(n, ast.AnnAssign) and getattr(n.target, 'id', None) == 'email'), None)
    if not field or getattr(field.value, 'value', None) != '':
        return False, 'User has no email field with a default of ""'
    show = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'format_user'), None)
    if not show or 'email' not in {a.attr for a in ast.walk(show) if isinstance(a, ast.Attribute)}:
        return False, 'format_user does not use the email'
    return ('<' in ast.get_source_segment(repo['users/model.py'], show), 'format_user shows name <email>')


def typo_fixed(repo):
    return parses(repo, 'stats/summary.py') is None and not re.search(r'\btotl\b', repo['stats/summary.py']) and 'total' in names_used(repo['stats/summary.py'])


def grade_typo(repo, answer):
    return (typo_fixed(repo), 'the misspelled name is gone' if typo_fixed(repo) else 'the NameError is still there')


def grade_logger(repo, answer):
    want = ['log.py', 'api.py', 'worker.py', 'cli.py']
    missing = [name for name in want if name not in answer]
    return (not missing, 'the answer does not name ' + ', '.join(missing) if missing else 'all four files named')


def test_run_typo(repo):
    if typo_fixed(repo):
        return '==== 2 passed in 0.03s ===='
    return ('tests/test_summary.py F.\n\n    def summarize(values):\n        total = 0\n        for v in values:\n>           totl += v\nE           NameError: name \'totl\' is not defined\n\n'
            'stats/summary.py:4: NameError\n==== 1 failed, 1 passed in 0.04s ====')


TASKS = [
    dict(name='port', ask='Which port does the production server listen on? Look at the code and the settings.', grade=grade_port, repo={
        'app/server.py': 'from app.config import load\n\n\ndef main():\n    config = load("prod")\n    serve(port=config["port"])\n',
        'app/config.py': 'import os\nimport tomllib\n\n\ndef load(environment):\n    with open(f"settings/{environment}.toml", "rb") as f:\n        config = tomllib.load(f)\n    return config["server"]\n',
        'settings/dev.toml': '[server]\nport = 8000\n', 'settings/prod.toml': '[server]\nport = 8443\ntls = true\n', 'README.md': 'A small server.\n'}),
    dict(name='rename', ask='Rename the function fetch_all to fetch_every, everywhere it is defined or used.', grade=grade_rename, repo={
        'shop/store.py': 'ITEMS = ["apple", "pear"]\n\n\ndef fetch_all():\n    """All the items."""\n    return list(ITEMS)\n',
        'shop/report.py': 'from shop.store import fetch_all\n\n\ndef report():\n    return ", ".join(fetch_all())\n',
        'tests/test_store.py': 'from shop.store import fetch_all\n\n\ndef test_items():\n    assert "pear" in fetch_all()\n'}),
    dict(name='retries', ask='Requests give up too soon: make the retry limit 5.', grade=grade_retries, repo={
        'core/net.py': 'import time\n\nMAX_RETRIES = 3\nDELAY = 0.5\n\n\ndef get(client, url):\n    for attempt in range(MAX_RETRIES):\n        reply = client.get(url)\n        if reply.ok:\n            return reply\n        time.sleep(DELAY)\n    raise TimeoutError(url)\n',
        'core/api.py': 'from core.net import get\n\n\ndef users(client):\n    return get(client, "/users")\n', 'docs/notes.md': 'MAX_RETRIES used to be 3.\n'}),
    dict(name='email', ask='Add an email field (a string, empty by default) to the User dataclass, and make format_user show it as `name <email>`.', grade=grade_email, repo={
        'users/model.py': 'from dataclasses import dataclass\n\n\n@dataclass\nclass User:\n    name: str\n    age: int = 0\n\n\ndef format_user(user):\n    return user.name\n',
        'users/__init__.py': ''}),
    dict(name='typo', ask='The tests fail. Find out why and fix it, then check that they pass.', grade=grade_typo, test_run=test_run_typo, repo={
        'stats/summary.py': 'def summarize(values):\n    total = 0\n    for v in values:\n        totl += v\n    return {"count": len(values), "total": total}\n',
        'tests/test_summary.py': 'from stats.summary import summarize\n\n\ndef test_sum():\n    assert summarize([1, 2])["total"] == 3\n\n\ndef test_count():\n    assert summarize([])["count"] == 0\n'}),
    dict(name='logger', ask='Where is get_logger defined, and which files use it?', grade=grade_logger, repo={
        'common/log.py': 'import logging\n\n\ndef get_logger(name):\n    return logging.getLogger("app." + name)\n',
        'service/api.py': 'from common.log import get_logger\n\nLOG = get_logger("api")\n',
        'service/worker.py': 'from common.log import get_logger\n\nLOG = get_logger("worker")\n',
        'tools/cli.py': 'import common.log\n\nLOG = common.log.get_logger("cli")\n',
        'tools/format.py': 'def pad(text):\n    return text.ljust(20)\n'}),
]


# ---------------------------------------------------------------- the tools

def call_tool(name, parameters, repo, test_run):
    """The answer of a tool, as text. Changes `repo` for edit_file; runs nothing."""
    p = {k: v.strip() if k != 'old_text' and k != 'new_text' else v for k, v in parameters.items()}
    path = p.get('path', '').strip().lstrip('./').rstrip('/')
    if name == 'list_dir':
        prefix = path + '/' if path else ''
        found = sorted({f[len(prefix):].split('/')[0] + ('/' if '/' in f[len(prefix):] else '') for f in repo if f.startswith(prefix)})
        return '\n'.join(found) or 'no such directory'
    if name == 'read_file':
        return repo[path] if path in repo else 'no such file: ' + path
    if name == 'search':
        try:
            pattern = re.compile(p.get('pattern', ''))
        except re.error as error:
            return 'bad pattern: %s' % error
        hits = ['%s:%d: %s' % (f, i, line) for f in sorted(repo) if not path or f == path or f.startswith(path + '/') for i, line in enumerate(repo[f].splitlines(), 1) if pattern.search(line)]
        return '\n'.join(hits) or 'no matches'
    if name == 'edit_file':
        old, new = p.get('old_text', ''), p.get('new_text', '')
        if path not in repo:
            return 'no such file: ' + path
        count = repo[path].count(old) if old else 0
        if count != 1:
            return 'the old text must appear exactly once; it appears %d times' % count
        repo[path] = repo[path].replace(old, new)
        return 'edited ' + path
    if name == 'run_command':
        command = p.get('command', '')
        if re.fullmatch(r'(python3? -m )?pytest( [-\w./]+)*', command):
            return test_run(repo) if test_run else '==== 3 passed in 0.05s ===='
        return 'this command is not available here; use the other tools, or "pytest" to run the tests'
    return 'no such tool: ' + name


CALL = re.compile(r'<tool_call>\s*<function=([A-Za-z_]+)>(.*?)</function>\s*</tool_call>', re.S)
PARAMETER = re.compile(r'<parameter=([A-Za-z_]+)>\n?(.*?)\n?</parameter>', re.S)


def calls_of(text):
    part = text.split('</think>', 1)[1] if '</think>' in text else ''
    return [(name, dict(PARAMETER.findall(body))) for name, body in CALL.findall(part)]


# ---------------------------------------------------------------- the conversation

class Ring:
    """The ring seen by the agent: text in, text out, only the new text sent; counts and times of every turn."""

    def __init__(self, ask, tokenizer, fold=None, max_new=None):
        self.ask, self.tk, self.fold, self.max_new, self.closed = ask, tokenizer, fold, max_new, True

    def ids(self, text):
        ids = self.tk.encode(text, add_special_tokens=False).ids
        return [i % self.fold for i in ids] if self.fold else ids

    def plain(self, request):
        tokens, end = self.ask(request)
        if 'error' in end:
            raise RuntimeError('the ring refused %s: %s' % (list(request), end['error']))
        return end

    def turn(self, text, max_new):
        """Appends `text` and has the model write its turn; returns what happened."""
        ids = self.ids(text)
        started = time.monotonic()
        tokens, end = self.ask(dict(append=ids, max_new=self.max_new or max_new, stop=[END_OF_TURN]))
        if 'error' in end:
            raise RuntimeError('the ring refused the turn: ' + end['error'])
        self.closed = end['stopped']
        return dict(read=len(ids), written=len(tokens), stopped=end['stopped'], first_ms=end['first_ms'], ms=end['ms'], positions=end['positions'], wall_s=round(time.monotonic() - started, 2),
                    text=self.tk.decode(tokens, skip_special_tokens=False))

    def follow(self, body):
        """The opening of a turn after the model's own, closed by its end mark or by ours when it was cut."""
        return ('\n' if self.closed else '<|im_end|>\n') + body + '<|im_start|>assistant\n<think>\n'


def coding(ring, record):
    for name in UNFINISHED:
        ask = next(a for n, a, _ in quality.CODING if n == name)
        ring.plain(dict(reset=True))
        ring.closed = True
        turn = ring.turn(make.render(ask + quality.ASK), CODING_TOKENS)
        record['coding'].append(dict(task=name, **turn))
        yield


def agent(ring, record):
    ring.plain(dict(reset=True))
    prefix = '<|im_start|>system\n' + SYSTEM + '\n\n' + make.tools_block(quality.TOOLS) + '<|im_end|>\n'
    started = time.monotonic()
    end = ring.plain(dict(read=ring.ids(prefix)))
    record['prefix'] = dict(tokens=len(ring.ids(prefix)), ms=end.get('ms'), wall_s=round(time.monotonic() - started, 2))
    mark = ring.plain(dict(mark=True))['mark']
    for task in TASKS:
        ring.plain(dict(back=mark))
        ring.closed = True
        repo = dict(task['repo'])
        steps, answer = [], ''
        message = '<|im_start|>user\n' + task['ask'] + '<|im_end|>\n<|im_start|>assistant\n<think>\n'
        for _ in range(MOST_STEPS):
            step = ring.turn(message, STEP_TOKENS)
            steps.append(step)
            calls = calls_of(step['text'])
            if not step['stopped'] or not calls:
                answer = step['text'].split('</think>', 1)[-1]
                break
            outputs = [call_tool(name, parameters, repo, task.get('test_run'))[:OUTPUT_CHARS] for name, parameters in calls]
            step['calls'] = [dict(tool=name, parameters=parameters, output=out) for (name, parameters), out in zip(calls, outputs)]
            message = ring.follow('<|im_start|>user\n' + ''.join('<tool_response>\n' + out + '\n</tool_response>\n' for out in outputs) + '<|im_end|>\n')
            yield
        else:
            answer = ''
        passed, why = task['grade'](repo, answer.replace('<|im_end|>', ''))
        finished = bool(steps) and steps[-1]['stopped'] and not calls_of(steps[-1]['text'])
        record['agent'].append(dict(task=task['name'], passed=passed, why=why, finished=finished, steps=steps, changed={p: repo[p] for p in repo if repo[p] != task['repo'].get(p)}))
        yield


def run(ask, tokenizer, out, fold=None, max_new=None, may_go_on=lambda: True):
    """The whole check on the ring behind `ask`. `may_go_on()` is asked after every turn: false ends it there (a lease running short)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ring = Ring(ask, tokenizer, fold, max_new)
    record = dict(coding=[], prefix=None, agent=[], cut=False)

    def save():
        (out / 'transcript.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')

    for part in (coding, agent):
        for _ in part(ring, record):
            save()
            if not may_go_on():
                record['cut'] = True
                break
        if record['cut']:
            break
    save()
    return record


def summary(record):
    lines = ['programming (unfinished before): ' + ', '.join('%s %s, %d tokens' % (c['task'], 'ended' if c['stopped'] else 'cut', c['written']) for c in record['coding'])]
    if record['prefix']:
        lines.append('instructions and tools read once: %d tokens in %.1f s, then reused by every task' % (record['prefix']['tokens'], record['prefix']['wall_s']))
    lines.append('%-8s %-5s %5s %6s %7s %9s %s' % ('task', 'pass', 'steps', 'read', 'written', 'ring s', 'why'))
    for t in record['agent']:
        steps = t['steps']
        lines.append('%-8s %-5s %5d %6d %7d %9.1f %s%s' % (t['task'], 'pass' if t['passed'] else 'FAIL', len(steps), sum(s['read'] for s in steps), sum(s['written'] for s in steps), sum(s['ms'] for s in steps) / 1000, t['why'], '' if t['finished'] else ' (did not finish)'))
    lines.append('agent tasks passed: %d of %d%s' % (sum(t['passed'] for t in record['agent']), len(record['agent']), ' (the run was cut short)' if record['cut'] else ''))
    return '\n'.join(lines)
