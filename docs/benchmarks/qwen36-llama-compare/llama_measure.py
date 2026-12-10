#!/usr/bin/env python3
"""THE MEASUREMENT of Qwen3.6-35B-A3B on one machine with llama.cpp (and, if it runs the model, ik_llama.cpp). It runs ON THE NODE inside a detached systemd unit (llama_jobs.py `llama-start`) and, in the kit's rehearsal, on the
laptop (WSL) with a tiny random GGUF of the same shape (llama_rehearse.py). Python 3.9, standard library only. Reads a spec (JSON) and writes ONE result file, rewritten after every step, so a stop in the middle keeps what was measured.

What it measures, for each model file in the order of the spec (the same prompts as the ring's index entries, as token ids from llama_inputs.json; greedy; the draft ON as the headline, a row with it off beside):
  quality     llama-mesh-nll: the 8 quality texts of 384 tokens, nats a token (the ring's exact mean 3.03: PERF-255; its shortcuts +0.018: PERF-256)
  bench       llama-bench: coordinate descent over threads, flash attention, KV type, load mode, polling (generation), batch/ubatch and threads (prompt processing); the best of each is used below
  spec        llama-server one user, short calibration prompts: no draft, MTP with 2/3/4 drafts, DFlash with 8/15; the best draft setting
  headline    llama-server: one user writing the 20 coding prompts of PERF-365 (1,024 tokens, thinking on, greedy) and the chat of PERF-307 (128 tokens) with the draft ON; the same with it off (a separate row); reading 4,000 and
              16,000 tokens (each then writes 128); 8 users at once (slots) with the draft on and off, 128 tokens each (PERF-321); the memory the server holds and the disk
  second      the other library (ik_llama.cpp) the same way when the spec has it (its failures are recorded, never fatal)
Every step has a time allowance; a step that runs out of time stops where it is and says how far it got. Nothing is claimed here: the file holds numbers, settings, the programs' own output and what was not measured."""
import argparse
import datetime as dt
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llama_parse as parse

NOW = lambda: dt.datetime.now(dt.timezone.utc).isoformat()


class Out:
    """The result file, written whole (atomically) after every change."""

    def __init__(self, path, base):
        self.path, self.data, self.lock = Path(path), base, threading.Lock()
        self.save()

    def set(self, *keys_value):
        *keys, value = keys_value
        with self.lock:
            node = self.data
            for k in keys[:-1]:
                node = node.setdefault(k, {})
            node[keys[-1]] = value
        self.save()

    def append(self, key, value):
        with self.lock:
            self.data.setdefault(key, []).append(value)
        self.save()

    def save(self):
        with self.lock:
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.data, indent=1, default=str))
            tmp.replace(self.path)


def run(cmd, timeout, env=None, cwd=None, stdin=None):
    """A program to its end: (return code, stdout, stderr, seconds). A timeout kills it and says so."""
    began = time.monotonic()
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd, stdin=subprocess.DEVNULL if stdin is None else stdin)
        return p.returncode, p.stdout, p.stderr, time.monotonic() - began
    except subprocess.TimeoutExpired as e:
        return 'timeout', (e.stdout or b'').decode(errors='replace') if isinstance(e.stdout, bytes) else (e.stdout or ''), (e.stderr or b'').decode(errors='replace') if isinstance(e.stderr, bytes) else (e.stderr or ''), time.monotonic() - began


class Server:
    """One llama-server on localhost: started with its arguments, waited for until it answers /health, asked for completions, stopped (its log is read at the end)."""

    def __init__(self, binary, args, port, log, env=None):
        self.port, self.log_path, self.proc, self.args, self.binary = port, Path(log), None, list(args), binary
        # a systemd unit has no HOME and the static glibc has no name service: the programs get both, and no cache folder to fill (no network on the node anyway)
        self.env = dict(os.environ, HOME=os.environ.get('HOME') or '/root', LLAMA_CACHE=os.environ.get('LLAMA_CACHE') or '/tmp/llama-cache', **(env or {}))
        self.peak = {}
        self.sampling = False

    def start(self, timeout):
        self.log = open(self.log_path, 'wb')
        cmd = [str(self.binary)] + [str(a) for a in self.args] + ['--host', '127.0.0.1', '--port', str(self.port)]
        self.cmd = cmd
        began = time.monotonic()
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=self.env)
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError('server exited with %s: %s' % (self.proc.returncode, self.tail(2500)))
            try:
                c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
                c.request('GET', '/health')
                r = c.getresponse()
                body = r.read()
                if r.status == 200:
                    break
            except (OSError, http.client.HTTPException):
                pass
            if time.monotonic() - began > timeout:
                self.stop()
                raise TimeoutError('server not ready in %d s: %s' % (timeout, self.tail(2500)))
            time.sleep(1)
        self.load_seconds = time.monotonic() - began
        self.sampling = True
        threading.Thread(target=self._sample, daemon=True).start()
        return self.load_seconds

    def _sample(self):
        while self.sampling and self.proc and self.proc.poll() is None:
            try:
                s = parse.parse_proc_status(Path('/proc/%d/status' % self.proc.pid).read_text())
                for k, v in s.items():
                    if k in ('VmRSS', 'VmHWM', 'RssAnon', 'RssFile'):
                        self.peak[k] = max(self.peak.get(k, 0), v)
            except (OSError, ValueError):
                pass
            time.sleep(2)

    def memory(self):
        try:
            s = parse.parse_proc_status(Path('/proc/%d/status' % self.proc.pid).read_text())
        except OSError:
            s = {}
        try:
            system = parse.parse_meminfo(Path('/proc/meminfo').read_text())
        except OSError:
            system = {}
        return dict(now_kib=s, peak_sampled_kib=dict(self.peak), system_meminfo_kib=system)

    def complete(self, ids, n_predict, ignore_eos=False, timeout=1800, extra=None):
        body = dict(prompt=ids, n_predict=n_predict, temperature=0.0, top_k=1, seed=1, stream=False, cache_prompt=False, return_tokens=True, ignore_eos=ignore_eos)
        body.update(extra or {})
        began = time.monotonic()
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=timeout)
        c.request('POST', '/completion', json.dumps(body), {'Content-Type': 'application/json'})
        r = c.getresponse()
        raw = r.read()
        seconds = time.monotonic() - began
        if r.status != 200:
            raise RuntimeError('completion HTTP %d: %s' % (r.status, raw[:500]))
        out = parse.parse_completion(json.loads(raw))
        out['client_seconds'] = seconds
        out['prompt_tokens_sent'] = len(ids)
        return out

    def tail(self, n=3000):
        try:
            self.log.flush()
            return self.log_path.read_text(errors='replace')[-n:]
        except OSError:
            return ''

    def stop(self):
        self.sampling = False
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(30)
        try:
            self.log.close()
        except Exception:      # noqa: BLE001
            pass
        return self.log_path.read_text(errors='replace') if self.log_path.exists() else ''


class Ctx:
    def __init__(self, spec, out):
        self.spec, self.out = spec, out
        self.begin = time.monotonic()
        self.deadline = self.begin + spec['minutes'] * 60
        self.inputs = json.loads(Path(spec['inputs']).read_text())
        self.work = Path(spec['work'])
        self.work.mkdir(parents=True, exist_ok=True)
        self.lim = spec.get('limits', {})
        self.port = spec.get('port', 18080)
        self.seq = 0

    def left(self):
        return self.deadline - time.monotonic()

    def lib_bin(self, lib, name):
        return Path(self.spec['bins'][lib]) / name

    def log_path(self, label):
        self.seq += 1
        return self.work / ('%02d-%s.log' % (self.seq, label.replace('/', '_').replace(' ', '_')))


def step(ctx, name, allowance_s, fn, *a, **kw):
    """A step with its time allowance: run, record the seconds and any error, never raise. `fn(deadline)` gets the monotonic deadline it must keep."""
    deadline = min(time.monotonic() + allowance_s, ctx.deadline)
    began = time.monotonic()
    row = dict(step=name, started=NOW(), allowance_s=round(allowance_s))
    if deadline - began < 20:
        row.update(skipped='no time left', left_s=round(ctx.left()))
        ctx.out.append('steps', row)
        return None
    try:
        result = fn(deadline, *a, **kw)
        row.update(ok=True)
    except Exception as e:      # noqa: BLE001
        result = None
        row.update(ok=False, error='%s: %s' % (type(e).__name__, str(e)[:1500]), trace=traceback.format_exc()[-1500:])
    row.update(seconds=round(time.monotonic() - began, 1))
    ctx.out.append('steps', row)
    return result


# ---------------------------------------------------------------- environment
def environment(ctx):
    sh = lambda cmd: run(cmd, 20)[1].strip()
    cpu = Path('/proc/cpuinfo').read_text()
    mem = Path('/proc/meminfo').read_text()
    env = dict(cpu=parse.cpu_info(cpu), meminfo_kib=parse.parse_meminfo(mem), kernel=sh(['uname', '-r']), python=sys.version.split()[0],
               thp=_read('/sys/kernel/mm/transparent_hugepage/enabled'), numa_nodes=sorted(p.name for p in Path('/sys/devices/system/node').glob('node[0-9]*')),
               governor=_read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'), nproc=os.cpu_count(),
               lscpu=sh(['lscpu']) if shutil.which('lscpu') else None, numactl=sh(['numactl', '-H']) if shutil.which('numactl') else None, swap_kib=parse.parse_meminfo(mem).get('SwapTotal'))
    for lib, directory in ctx.spec['bins'].items():
        if not directory:
            continue
        info = {}
        for tool in ctx.spec['tools'][lib]:
            f = Path(directory) / tool
            if f.exists():
                import hashlib
                h = hashlib.sha256(f.read_bytes()).hexdigest()
                info[tool] = h
        env['binaries_' + lib] = info
        rc, so, se, _ = run([Path(directory) / 'llama-bench', '--version'], 30)
        env['version_' + lib] = (so + se).strip()[-300:]
    ctx.out.set('environment', env)
    # the instruction sets the program uses (the server's system_info line) come with the first server log below
    return env


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


# ---------------------------------------------------------------- tokenizer check
def tokencheck(ctx, deadline, model):
    rows = []
    for item in ctx.inputs['tokencheck']:
        f = ctx.work / 'tokcheck.txt'
        f.write_text(item['text'], encoding='utf-8')
        rc, so, se, s = run([ctx.lib_bin('llama', 'llama-tokenize'), '-m', model['path'], '--ids', '--no-bos', '--no-escape', '-f', f, '--log-disable'], 300)
        try:
            ids = parse.parse_tokenize(so)
        except ValueError:
            rows.append(dict(name=item['name'], error=(so + se)[-300:]))
            continue
        same = ids == item['ids']
        diff = None if same else next((i for i, (a, b) in enumerate(zip(ids, item['ids'])) if a != b), min(len(ids), len(item['ids'])))
        rows.append(dict(name=item['name'], same=same, ring_tokens=len(item['ids']), llama_tokens=len(ids), first_difference=diff, hf_round_trip=item['round_trip']))
    ctx.out.set('tokenizer_check', model['quant'], dict(items=rows, all_same=all(r.get('same') for r in rows), note='texts are the HF tokenizer\'s decode of the ring\'s own ids; llama.cpp tokenizes them with the vocabulary and pre-tokenizer inside the GGUF'))
    return rows


# ---------------------------------------------------------------- quality
def quality(ctx, deadline, model, threads):
    rc, so, se, s = run([ctx.lib_bin('llama', 'llama-mesh-nll'), '-m', model['path'], '-t', threads, '--texts', ctx.spec['texts']], max(60, deadline - time.monotonic()))
    if rc != 0:
        raise RuntimeError('llama-mesh-nll exit %s: %s' % (rc, (se or so)[-800:]))
    r = parse.parse_nll(so)
    r.update(seconds=round(s, 1), threads=threads, model=model['name'], quant=model['quant'], kv_cache='f16 (default)', flash_attention='auto (default)',
             ring=dict(exact_mean_nats=3.03, shortcuts_over_exact=0.018, rule=0.03, source='PERF-255, PERF-256'),
             note='nats a token over the 383 predictions of each of the 8 texts of 384 tokens, one forward pass per text without a BOS token, as the ring\'s quality check; the difference to the ring\'s exact 3.03 mixes the weights\' quantization and the BF16 to float32 arithmetic of the two engines')
    ctx.out.set('quality', model['quant'], r)
    return r


# ---------------------------------------------------------------- llama-bench
def bench(ctx, lib, model, deadline, label, args):
    """One llama-bench run; `args` is a list of (flag, [values]) (llama-bench takes comma lists and runs their product). Returns the parsed rows."""
    cmd = [ctx.lib_bin(lib, 'llama-bench'), '-m', model['path'], '-o', 'json', '-r', ctx.lim.get('bench_reps', 2)]
    for flag, values in args:
        cmd += [flag, ','.join(str(x) for x in values)]
    rc, so, se, s = run(cmd, max(60, min(ctx.spec.get('bench_timeout', 1500), deadline - time.monotonic())))
    row = dict(label=label, lib=lib, quant=model['quant'], command=[str(c) for c in cmd], seconds=round(s, 1), returncode=rc)
    try:
        row['rows'] = parse.parse_bench(so)
    except ValueError as e:
        row['error'] = '%s: %s' % (e, (se or so)[-600:])
    ctx.out.append('bench_runs', row)
    return row.get('rows') or []


def setting(row):
    """A bench row as the settings that made it."""
    if not row:
        return None
    return dict(threads=row.get('n_threads'), flash_attn=row.get('flash_attn'), type_k=row.get('type_k'), type_v=row.get('type_v'), batch=row.get('n_batch'), ubatch=row.get('n_ubatch'),
                tokens_per_second=row.get('avg_ts'), sd=row.get('stddev_ts'))


def is_on(value):
    return str(value).lower() in ('1', 'true', 'on', 'enabled', 'auto')


def bench_sweep(ctx, lib, model, deadline):
    """Coordinate descent: generation first (threads x flash attention, then the library's knobs one at a time, each kept only if it is better by 2 percent: the spread between runs is of that order), then prompt processing (threads, ubatch).
    The KV cache stays f16 in every setting: a quantized cache would change the answers, and the quality is measured with the default. Returns the settings to serve with."""
    threads = ctx.spec['threads']
    n = ctx.lim.get('tg_tokens', 64)
    cfg = ctx.spec.get('lib_flags', {}).get(lib, {})
    rows = bench(ctx, lib, model, deadline, 'tg: threads x flash attention', [('-p', [0]), ('-n', [n]), ('-t', threads), ('-fa', cfg.get('fa_values', [0, 1]))])
    tg = parse.best(rows, 'tg')
    best = dict(threads=tg['n_threads'], fa=1 if is_on(tg.get('flash_attn')) else 0, knobs={})
    log = [dict(what='stage 1: threads x flash attention', tokens_per_second=tg['avg_ts'], threads=best['threads'], fa=best['fa'])]

    def base_args():
        a = [('-p', [0]), ('-n', [n]), ('-t', [best['threads']]), ('-fa', [best['fa']])]
        return a + [(k['bench'], [best['knobs'][k['name']]]) for k in cfg.get('knobs', []) if k['name'] in best['knobs']]
    for knob in cfg.get('knobs', []):
        if time.monotonic() > deadline - 90:
            log.append(dict(knob=knob['name'], skipped='no time'))
            break
        r2 = [r for r in bench(ctx, lib, model, deadline, 'tg: %s' % knob['name'], base_args() + [(knob['bench'], knob['values'])]) if r['test'] == 'tg']
        if len(r2) != len(knob['values']):
            log.append(dict(knob=knob['name'], error='%d rows for %d values' % (len(r2), len(knob['values']))))
            continue
        top = max(range(len(r2)), key=lambda i: r2[i]['avg_ts'])
        log.append(dict(knob=knob['name'], values=knob['values'], tokens_per_second=[r['avg_ts'] for r in r2], best_value=knob['values'][top], kept=r2[top]['avg_ts'] > tg['avg_ts'] * 1.02 and str(knob['values'][top]) != str(knob['default'])))
        if r2[top]['avg_ts'] > tg['avg_ts'] * 1.02 and str(knob['values'][top]) != str(knob['default']):
            tg = r2[top]
            best['knobs'][knob['name']] = knob['values'][top]
    pp_args = [('-p', [ctx.lim.get('pp_tokens', 512)]), ('-n', [0]), ('-t', sorted(set([best['threads'], max(threads)]))), ('-b', [2048]), ('-ub', ctx.spec['ubatch']), ('-fa', [best['fa']])]
    pp_args += [(k['bench'], [best['knobs'][k['name']]]) for k in cfg.get('knobs', []) if k['name'] in best['knobs']]
    pp_rows = bench(ctx, lib, model, deadline, 'pp: threads x ubatch', pp_args)
    pp = parse.best(pp_rows, 'pp') if pp_rows else None
    choice = dict(generation=best, generation_row=setting(tg), prompt=setting(pp), log=log, knobs=best['knobs'])
    ctx.out.set('bench_best', lib, model['quant'], choice)
    return choice


# ---------------------------------------------------------------- llama-server
def supported(ctx, lib, flags):
    """Of the optional server flags, the ones this build's own --help mentions (a flag a build does not know would stop the server: ik_llama.cpp's differ from llama.cpp's). What is dropped is recorded."""
    cache = ctx.__dict__.setdefault('_help', {})
    if lib not in cache:
        rc, so, se, _ = run([ctx.lib_bin(lib, 'llama-server'), '--help'], 60)
        cache[lib] = so + se
    out, dropped, i = [], [], 0
    while i < len(flags):
        f = flags[i]
        group = [f]
        j = i + 1
        while j < len(flags) and not str(flags[j]).startswith('-'):
            group.append(flags[j])
            j += 1
        if str(f) in cache[lib]:
            out += group
        else:
            dropped.append(str(f))
        i = j
    if dropped:
        ctx.out.append('notes', '%s server: flags not in its --help, left out: %s' % (lib, ', '.join(dropped)))
    return out


def spec_args(lib, spec):
    if not spec or not spec.get('type'):
        return []
    if lib == 'llama':
        return ['-md', spec['draft'], '--spec-type', spec['type'], '--spec-draft-n-max', spec['n_max']]
    kind = {'draft-mtp': 'mtp', 'draft-dflash': 'dflash'}[spec['type']]
    return ['-md', spec['draft'], '--spec-type', '%s:n_max=%d%s' % (kind, spec['n_max'], ',p_min=0.0' if kind == 'mtp' else '')]


def server_args(ctx, lib, model, choice, ctx_size, slots, spec=None):
    g = choice['generation_row']
    p = choice.get('prompt') or g
    cfg = ctx.spec.get('lib_flags', {}).get(lib, {})
    a = ['-m', model['path'], '-c', ctx_size, '-np', slots, '-t', g['threads'], '-tb', p['threads'] or g['threads'], '-b', p['batch'] or 2048, '-ub', p['ubatch'] or 512,
         '-fa', 'on' if is_on(g['flash_attn']) else 'off']
    a += supported(ctx, lib, cfg.get('server_extra', []))
    for knob in cfg.get('knobs', []):
        if knob['name'] in choice.get('knobs', {}):
            template = knob['server'].get(str(choice['knobs'][knob['name']]))
            if template:
                a += supported(ctx, lib, [str(t).replace('{v}', str(choice['knobs'][knob['name']])) for t in template])
    return a + spec_args(lib, spec)


def session(ctx, lib, model, choice, label, ctx_size, slots, spec, fn, allowance_s):
    """Start a server, run `fn(server, deadline)` against it, stop it; the memory it held and what its log says are recorded with the label."""
    deadline = min(time.monotonic() + allowance_s, ctx.deadline)
    ctx.sessions_started = getattr(ctx, 'sessions_started', 0) + 1      # each session its own port: ik_llama.cpp's server could not bind the port of the one just stopped (TIME_WAIT)
    port = ctx.port + (ctx.sessions_started % 200)
    srv = Server(ctx.lib_bin(lib, 'llama-server'), server_args(ctx, lib, model, choice, ctx_size, slots, spec), port, ctx.log_path('%s-%s' % (lib, label)), env=ctx.spec.get('lib_flags', {}).get(lib, {}).get('env'))
    record = dict(label=label, lib=lib, quant=model['quant'], command=None, spec=spec and {k: spec[k] for k in ('name', 'type', 'n_max') if k in spec}, slots=slots, ctx=ctx_size)
    try:
        record['load_seconds'] = round(srv.start(min(ctx.spec.get('server_start_seconds', 900), max(60, deadline - time.monotonic()))), 1)
        record['command'] = [str(c) for c in srv.cmd]
        try:      # one short untimed request first: the first one after a start pays page faults of the weights and the graph's allocation, which would count against the first row of the session
            srv.complete(ctx.inputs['chat']['ids'], 8, ignore_eos=True, timeout=600)
        except Exception as e:      # noqa: BLE001
            record['warmup_error'] = str(e)[:300]
        result = fn(srv, deadline)
        record['memory'] = srv.memory()
        record['result'] = result
        return record
    finally:
        log = srv.stop()
        record['log'] = parse.parse_server_log(log)
        record.setdefault('command', [str(c) for c in srv.args])
        ctx.out.append('sessions', record)


def writing(srv, deadline, prompts, tokens, ignore_eos=False):
    """One user, one prompt after the other. Returns the rows (without the tokens) and what the pooled rate is."""
    rows, all_tokens = [], []
    for i, ids in enumerate(prompts):
        if time.monotonic() > deadline:
            break
        r = srv.complete(ids, tokens, ignore_eos=ignore_eos, timeout=int(max(60, deadline - time.monotonic() + 120)))
        all_tokens.append(r.pop('tokens', None))
        r['index'] = i
        rows.append(r)
    return rows, all_tokens


def summarize_writing(rows):
    # the ring's figure: tokens written over the seconds spent writing, the prompt's read (and the first token that comes with it) apart
    return dict(prompts_done=len(rows), pooled_tokens_per_second=parse.pooled_rate(rows, 'predicted_n', 'predicted_ms'), per_prompt=parse.stats([r.get('write_tokens_per_second') for r in rows]),
                tokens_written=sum(r.get('predicted_n') or 0 for r in rows), draft_taken_share=(sum(r.get('draft_n_accepted') or 0 for r in rows) / sum(r.get('draft_n') or 0 for r in rows)) if any(r.get('draft_n') for r in rows) else None,
                ended_by=sorted(set(str(r.get('stop_type')) for r in rows)), reading=parse.stats([r.get('prompt_tokens_per_second') for r in rows]))


def one_user(ctx, lib, model, choice, label, spec, plan_rows, allowance_s, reads=True, n_ctx=None):
    """One server (one slot), the rows of `plan_rows` ('coding', n | 'chat', reps | 'read', size, reps) in order."""
    n_ctx = n_ctx or ctx.lim.get('ctx_single', 20480)
    inputs = ctx.inputs

    def work(srv, deadline):
        result = {}
        for what, *args in plan_rows:
            if time.monotonic() > deadline:
                result.setdefault('not_run', []).append(what)
                continue
            if what == 'coding':
                n, tokens = args
                prompts = [c['ids'] for c in inputs['coding'][:n]]
                rows, toks = writing(srv, deadline, prompts, tokens)
                result['coding'] = dict(summary=summarize_writing(rows), planned=n, tokens_asked=tokens, rows=rows)
                result['coding_tokens'] = [t for t in toks]
            elif what == 'chat':
                reps, tokens = args
                rows, toks = writing(srv, deadline, [inputs['chat']['ids']] * reps, tokens, ignore_eos=True)
                result['chat'] = dict(summary=summarize_writing(rows), planned=reps, tokens_asked=tokens, rows=rows, first_tokens=toks[0][:16] if toks and toks[0] else None)
            elif what == 'read':
                size, reps, tokens = args
                key = str(size)
                rows, _ = writing(srv, deadline, [inputs['read'][key]['ids']] * reps, tokens, ignore_eos=True)
                result['read_' + key] = dict(summary=dict(prompt_tokens=len(inputs['read'][key]['ids']), reading=parse.stats([r.get('prompt_tokens_per_second') for r in rows]), writing_after=parse.stats([r.get('write_tokens_per_second') for r in rows]),
                                                         draft_taken_share=summarize_writing(rows)['draft_taken_share']), planned=reps, rows=rows)
        return result
    return session(ctx, lib, model, choice, label, n_ctx, 1, spec, work, allowance_s)


def users(ctx, lib, model, choice, label, spec, allowance_s, reps):
    n = len(ctx.inputs['users']['prompts'])
    tokens = ctx.lim.get('users_tokens', ctx.inputs['users']['tokens'])

    def work(srv, deadline):
        runs = []
        for rep in range(reps):
            if time.monotonic() > deadline:
                break
            results, errors = [None] * n, []

            def one(i):
                try:
                    results[i] = srv.complete(ctx.inputs['users']['prompts'][i], tokens, ignore_eos=True, timeout=int(max(60, deadline - time.monotonic() + 300)))
                except Exception as e:      # noqa: BLE001
                    errors.append('%d: %s' % (i, e))
            began = time.monotonic()
            threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            wall = time.monotonic() - began
            ok = [r for r in results if r]
            for r in ok:
                r.pop('tokens', None)
            runs.append(dict(wall_seconds=wall, users=n, answered=len(ok), errors=errors, tokens_written=sum(r.get('predicted_n') or 0 for r in ok),
                             together_tokens_per_second_over_wall=sum(r.get('predicted_n') or 0 for r in ok) / wall if wall else None,
                             each_tokens_per_second=parse.stats([r.get('write_tokens_per_second') for r in ok]), together_sum_of_each=sum(r.get('write_tokens_per_second') or 0 for r in ok),
                             draft_taken_share=summarize_writing(ok)['draft_taken_share'] if ok else None, rows=ok))
        return dict(runs=runs, planned=reps, tokens_asked=tokens)
    return session(ctx, lib, model, choice, label, ctx.lim.get('ctx_users', 8192), n, spec, work, allowance_s)


# ---------------------------------------------------------------- the speculative settings
def spec_candidates(ctx, model):
    d = ctx.spec['drafts']
    out = [dict(name='none', type=None)]
    mtp_files = [('mtp-q8', d.get('mtp_q8')), ('mtp-q4', d.get('mtp_q4'))]
    for n in ctx.spec['spec_n_max'].get('draft-mtp', [3]):
        out.append(dict(name='mtp-q8-n%d' % n, type='draft-mtp', n_max=n, draft=d['mtp_q8'], draft_file='mtp-q8'))
    if model['quant'].startswith('Q4') and d.get('mtp_q4'):
        out.append(dict(name='mtp-q4-n3', type='draft-mtp', n_max=3, draft=d['mtp_q4'], draft_file='mtp-q4'))
    if d.get('dflash'):
        for n in ctx.spec['spec_n_max'].get('draft-dflash', [8]):
            out.append(dict(name='dflash-n%d' % n, type='draft-dflash', n_max=n, draft=d['dflash'], draft_file='dflash'))
    return out


def spec_sweep(ctx, lib, model, choice, deadline):
    """Calibration prompts (the chat and two coding prompts, 256 tokens), one server a candidate. Returns the candidates ranked by their pooled writing rate; `none` is among them as the yardstick."""
    cal = ctx.inputs['calibration']
    tokens = ctx.lim.get('calibration_tokens', 192)
    results = []
    candidates = spec_candidates(ctx, model)
    per = max(60, (deadline - time.monotonic()) / max(1, len(candidates)))
    for cand in candidates:
        if time.monotonic() > deadline - 30:
            results.append(dict(name=cand['name'], skipped='no time'))
            continue

        def work(srv, dl):
            prompts = [cal['chat']] + cal['coding'][:ctx.lim.get('calibration_coding', 2)]
            rows, _ = writing(srv, dl, prompts, tokens, ignore_eos=False)
            return summarize_writing(rows)
        try:
            rec = session(ctx, lib, model, choice, 'spec-' + cand['name'], ctx.lim.get('ctx_calibration', 4096), 1, cand, work, per)
            results.append(dict(name=cand['name'], type=cand['type'], n_max=cand.get('n_max'), draft_file=cand.get('draft_file'), draft=cand.get('draft'), rate=rec['result']['pooled_tokens_per_second'], taken=rec['result']['draft_taken_share'],
                                prompts_done=rec['result']['prompts_done']))
        except Exception as e:      # noqa: BLE001
            results.append(dict(name=cand['name'], type=cand['type'], error='%s: %s' % (type(e).__name__, str(e)[:600])))
    ranked = sorted([r for r in results if r.get('rate')], key=lambda r: -r['rate'])
    best_on = next((r for r in ranked if r['type']), None)
    mtp = next((r for r in ranked if r['type'] == 'draft-mtp'), None)
    dflash = next((r for r in ranked if r['type'] == 'draft-dflash'), None)
    none = next((r for r in ranked if not r['type']), None)
    out = dict(results=results, best_with_draft=best_on, best_mtp=mtp, best_dflash=dflash, no_draft=none)
    ctx.out.set('spec_sweep', lib, model['quant'], out)
    return out


def spec_of(entry, ctx):
    if not entry:
        return None
    return dict(name=entry['name'], type=entry['type'], n_max=entry['n_max'], draft=entry['draft'], draft_file=entry['draft_file'])


# ---------------------------------------------------------------- one model with one library
def headline(ctx, lib, model, choice, sweep, deadline):
    lim = ctx.lim
    coding_n, coding_tokens = lim.get('coding_prompts', 20), lim.get('coding_tokens', 1024)
    secondary_n = lim.get('coding_secondary', 6)
    chat_tokens = lim.get('chat_tokens', 128)
    total = max(60, deadline - time.monotonic())
    best = spec_of(sweep['best_with_draft'], ctx) if sweep else None
    other = None
    if sweep:      # the other draft type, for its own row on the secondary prompts
        pick = sweep['best_dflash'] if best and best['type'] == 'draft-mtp' else sweep['best_mtp']
        other = spec_of(pick, ctx)
    # the headline: the draft ON, the chat, the reads, then PERF-365's prompts as many as the time allows (the reads come before them: on the first small launch the prompts used up the whole allowance and the reads did not run); then (rows, in this order) the users, the draft off, the users with it off, the other draft type
    rows = lim.get('rows', ['on', 'users_on', 'off', 'users_off', 'other'])
    reads = [('read', size, lim.get('read_reps', {}).get(str(size), 2), chat_tokens) for size in lim.get('read_sizes', [4000, 16000])]
    if best:
        if 'on' in rows:
            step(ctx, 'headline one user, draft on (%s) %s %s' % (best['name'], lib, model['quant']), total * 0.40,
                 lambda dl: one_user(ctx, lib, model, choice, 'one-user-draft-on', best, [('chat', 3, chat_tokens)] + reads + [('coding', coding_n, coding_tokens)], dl - time.monotonic()))
    else:
        ctx.out.append('notes', '%s %s: no draft setting worked in the sweep: no drafts-on row' % (lib, model['quant']))
    if lib == 'ik' and 'users_on' in rows:
        ctx.out.append('notes', 'ik: speculative decoding is limited to one server slot by the library itself: no drafts-on row for 8 users')
        rows = [r for r in rows if r != 'users_on']
    if 'users_on' in rows and best:
        step(ctx, 'users %d draft on %s %s' % (len(ctx.inputs['users']['prompts']), lib, model['quant']), total * 0.10,
             lambda dl: users(ctx, lib, model, choice, 'users-draft-on', best, dl - time.monotonic(), lim.get('users_reps', 2)))
    if 'off' in rows:
        step(ctx, 'draft off one user %s %s' % (lib, model['quant']), total * 0.16,
             lambda dl: one_user(ctx, lib, model, choice, 'one-user-draft-off', None, [('chat', 3, chat_tokens), ('coding', secondary_n, coding_tokens), ('read', 4000, 2, chat_tokens)], dl - time.monotonic()))
    if 'users_off' in rows:
        step(ctx, 'users draft off %s %s' % (lib, model['quant']), total * 0.08,
             lambda dl: users(ctx, lib, model, choice, 'users-draft-off', None, dl - time.monotonic(), lim.get('users_reps', 2)))
    if other and 'other' in rows:
        step(ctx, 'other draft (%s) %s %s' % (other['name'], lib, model['quant']), total * 0.14,
             lambda dl: one_user(ctx, lib, model, choice, 'one-user-other-draft', other, [('chat', 3, chat_tokens), ('coding', secondary_n, coding_tokens)], dl - time.monotonic(), n_ctx=lim.get('ctx_calibration', 4096) * 2))
    ctx.out.set('headline_choice', lib, model['quant'], dict(best_with_draft=best, other=other))


def one_model(ctx, lib, model, share_s, with_quality=True, only_bench_and_one_user=False):
    started = time.monotonic()
    stop = min(started + share_s, ctx.deadline)
    left = lambda: stop - time.monotonic()
    if lib == 'llama':
        if with_quality and not ctx.spec.get('no_quality'):
            step(ctx, 'tokenizer check %s' % model['quant'], min(180, share_s * 0.04), lambda dl: tokencheck(ctx, dl, model))
            step(ctx, 'quality %s' % model['quant'], max(120, share_s * 0.05), lambda dl: quality(ctx, dl, model, max(ctx.spec['threads'])))
    choice = step(ctx, 'bench sweep %s %s' % (lib, model['quant']), left() * 0.22, lambda dl: bench_sweep(ctx, lib, model, dl))
    if not choice:
        return
    sweep = step(ctx, 'spec sweep %s %s' % (lib, model['quant']), left() * 0.22, lambda dl: spec_sweep(ctx, lib, model, choice, dl))
    step(ctx, 'headline %s %s' % (lib, model['quant']), left() - 30, lambda dl: headline(ctx, lib, model, choice, sweep, dl))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    out_path = Path(spec['out']) / ('%s.json' % spec['name'])
    Path(spec['out']).mkdir(parents=True, exist_ok=True)
    Path(spec['work']).mkdir(parents=True, exist_ok=True)
    os.chdir(spec['work'])      # ik_llama.cpp's programs write a `llama.log` into the working folder: it is the run's own folder, not wherever the job was started from
    out = Out(out_path, dict(schema='mesh-llama-single-vm-v1', name=spec['name'], target=spec['target'], rehearsal=bool(spec.get('rehearse')), started=NOW(), spec={k: v for k, v in spec.items() if k not in ('inputs',)},
                             complete=False, steps=[], notes=[]))
    ctx = Ctx(spec, out)
    environment(ctx)
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        models = spec['models']
        share = spec.get('shares', {})
        for m in models:
            m['name'] = Path(m['path']).name
        total = ctx.left()
        ik_share = share.get('ik', 0.14) if spec['bins'].get('ik') else 0.0
        per_model = total * (1 - ik_share - 0.04) / max(1, len(models))
        for m in models:
            one_model(ctx, 'llama', m, per_model)
        if spec['bins'].get('ik'):
            ctx.lim = dict(spec.get('limits', {}), **spec.get('limits_ik', {}))
            for m in models[:spec.get('ik_models', 1)]:
                one_model(ctx, 'ik', m, total * ik_share / min(len(models), spec.get('ik_models', 1)), with_quality=False)
    except BaseException as e:      # noqa: BLE001
        out.set('stopped_by', '%s: %s' % (type(e).__name__, e))
    out.set('finished', NOW())
    out.set('seconds', round(time.monotonic() - ctx.begin, 1))
    out.set('complete', True)
    print('measurement written', out_path, flush=True)


if __name__ == '__main__':
    main()
