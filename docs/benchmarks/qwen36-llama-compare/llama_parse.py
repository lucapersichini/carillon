"""Parsers of what llama.cpp's programs print, for llama_measure.py (they run on the node: Python 3.9, standard library only) and for the tests on real output of a tiny model (llama_test_parse.py). Pure functions; none of them
decides anything."""
import json
import math
import re


def last_json(text, opening='['):
    """The JSON value that ends the text (llama-bench -o json prints an array on stdout; logs go to stderr but a program may put a banner first)."""
    closing = {'[': ']', '{': '}'}[opening]
    end = text.rfind(closing)
    if end < 0:
        raise ValueError('no JSON in the output')
    depth = 0
    for at in range(end, -1, -1):
        c = text[at]
        if c == closing:
            depth += 1
        elif c == opening:
            depth -= 1
            if depth == 0:
                return json.loads(text[at:end + 1])
    raise ValueError('unbalanced JSON in the output')


BENCH_KEYS = ('n_prompt', 'n_gen', 'n_depth', 'n_threads', 'n_batch', 'n_ubatch', 'flash_attn', 'type_k', 'type_v', 'use_mmap', 'poll', 'n_gpu_layers', 'avg_ts', 'stddev_ts', 'avg_ns', 'model_size', 'model_n_params', 'build_commit',
              'build_number', 'cpu_info', 'model_type')


def parse_bench(text):
    """llama-bench -o json: one row per test (a prompt test `pp N` or a generation test `tg N`) with the settings it ran with and avg_ts (tokens a second) with its standard deviation."""
    rows = []
    for item in last_json(text, '['):
        row = {k: item[k] for k in BENCH_KEYS if k in item}
        row['test'] = 'pp' if item.get('n_prompt', 0) > 0 and item.get('n_gen', 0) == 0 else 'tg' if item.get('n_gen', 0) > 0 and item.get('n_prompt', 0) == 0 else 'pg'
        row['samples_ts'] = item.get('samples_ts')
        rows.append(row)
    if not rows or any(not isinstance(r.get('avg_ts'), (int, float)) for r in rows):
        raise ValueError('llama-bench rows without avg_ts')
    return rows


def best(rows, test):
    """The row of the test (`pp` or `tg`) with the highest tokens a second."""
    wanted = [r for r in rows if r['test'] == test]
    if not wanted:
        raise ValueError('no %s rows' % test)
    return max(wanted, key=lambda r: r['avg_ts'])


def parse_completion(response):
    """llama-server's /completion answer, reduced to what is measured: the tokens, how it ended and the server's own timings. Rates are recomputed from counts and times (the server's *_per_second fields are kept too)."""
    t = response.get('timings') or {}
    out = dict(
        tokens=response.get('tokens'),
        tokens_predicted=response.get('tokens_predicted', t.get('predicted_n')),
        tokens_evaluated=response.get('tokens_evaluated'),
        stop_type=response.get('stop_type'), truncated=response.get('truncated'),
        prompt_n=t.get('prompt_n'), prompt_ms=t.get('prompt_ms'), cache_n=t.get('cache_n'),
        predicted_n=t.get('predicted_n'), predicted_ms=t.get('predicted_ms'),
        draft_n=t.get('draft_n'), draft_n_accepted=t.get('draft_n_accepted'),
        server_prompt_per_second=t.get('prompt_per_second'), server_predicted_per_second=t.get('predicted_per_second'))
    if out['prompt_n'] and out['prompt_ms']:
        out['prompt_tokens_per_second'] = 1000.0 * out['prompt_n'] / out['prompt_ms']
    if out['predicted_n'] and out['predicted_ms']:
        out['write_tokens_per_second'] = 1000.0 * out['predicted_n'] / out['predicted_ms']
    if out['draft_n']:
        out['draft_taken_share'] = float(out['draft_n_accepted'] or 0) / out['draft_n']
    return out


def stats(values):
    values = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not values:
        return dict(n=0)
    n = len(values)
    mean = sum(values) / n
    s = sorted(values)
    median = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return dict(n=n, mean=mean, median=median, sd=sd, min=s[0], max=s[-1])


def pooled_rate(rows, count_key, ms_key):
    """Tokens over time summed over the rows (how the ring's own figure is made: all the tokens written over all the seconds writing)."""
    count = sum(r[count_key] for r in rows if r.get(count_key) and r.get(ms_key))
    ms = sum(r[ms_key] for r in rows if r.get(count_key) and r.get(ms_key))
    return 1000.0 * count / ms if ms else None


SIZE = re.compile(r'([A-Za-z_ ]*?)\s*(model|KV|RS|compute|output) buffer size\s*=\s*([0-9.]+) MiB')
ACCEPT = re.compile(r'draft acceptance\s*=\s*([0-9.]+)\s*\(\s*([0-9]+) accepted\s*/\s*([0-9]+) generated\)(?:, mean len\s*=\s*([0-9.]+))?')


def parse_server_log(text):
    """What the server's log says (it is started with -lv 4: the system_info line and the buffer sizes are printed from that level): the instruction sets the build uses, the sizes of the buffers in MiB summed by kind (model, KV, recurrent state,
    compute; the draft's context adds its own), the draft's acceptance in the last request, and the lines that look like errors."""
    out = {}
    info = re.findall(r'system_info:\s*(.*)', text)
    if info:
        out['system_info'] = info[0].strip()
    sizes = {}
    for who, kind, mib in SIZE.findall(text):
        sizes[kind] = sizes.get(kind, 0.0) + float(mib)
    if sizes:
        out['buffers_mib'] = {k: round(v, 2) for k, v in sizes.items()}
    acc = ACCEPT.findall(text)
    if acc:
        last = acc[-1]
        out['draft_acceptance_last'] = dict(rate=float(last[0]), accepted=int(last[1]), generated=int(last[2]), mean_len=float(last[3]) if last[3] else None)
    fit = re.findall(r'projected to use ([0-9]+) MiB of host memory', text)
    if fit:
        out['projected_host_mib'] = int(fit[0])
    out['errors'] = [l.strip()[:300] for l in text.splitlines() if re.search(r'(error|failed|abort|segmentation|illegal instruction|out of memory)', l, re.I)][:12]
    return out


def parse_nll(text):
    """llama-mesh-nll's lines: one JSON object a text and a last {"all": ...}."""
    texts, total = [], None
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith('{'):
            continue
        item = json.loads(line)
        if 'all' in item:
            total = item['all']
        else:
            texts.append(item)
    if total is None or not texts:
        raise ValueError('llama-mesh-nll printed no total')
    if abs(sum(t['nll_sum'] for t in texts) / sum(t['positions'] for t in texts) - total['nll_mean']) > 1e-6 * max(1.0, abs(total['nll_mean'])):
        raise ValueError('llama-mesh-nll total is not the mean of its texts')
    return dict(texts=texts, all=total, mean_of_text_means=sum(t['nll_mean'] for t in texts) / len(texts))


def parse_tokenize(text):
    """llama-tokenize --ids: '[1, 2, 3]' on stdout."""
    found = re.findall(r'\[[0-9,\s-]*\]', text)
    if not found:
        raise ValueError('llama-tokenize printed no id list')
    return json.loads(found[-1])


def parse_proc_status(text):
    out = {}
    for key in ('VmRSS', 'VmHWM', 'VmSize', 'RssAnon', 'RssFile', 'Threads'):
        m = re.search(r'^%s:\s+([0-9]+)' % key, text, re.M)
        if m:
            out[key] = int(m.group(1))
    return out


def parse_meminfo(text):
    out = {}
    for key in ('MemTotal', 'MemFree', 'MemAvailable', 'Cached', 'Buffers', 'AnonPages', 'Mapped', 'HugePages_Total', 'Hugepagesize'):
        m = re.search(r'^%s:\s+([0-9]+)' % key, text, re.M)
        if m:
            out[key] = int(m.group(1))
    return out


def cpu_info(text):
    """Model name, core count and the flags that matter, from /proc/cpuinfo."""
    names = re.findall(r'^model name\s*:\s*(.*)$', text, re.M)
    flags = set(re.findall(r'^flags\s*:\s*(.*)$', text, re.M)[0].split()) if re.search(r'^flags\s*:', text, re.M) else set()
    interesting = ['avx2', 'fma', 'f16c', 'bmi2', 'avx512f', 'avx512bw', 'avx512vl', 'avx512dq', 'avx512_vnni', 'avx512_bf16', 'avx512vbmi', 'avx512_vbmi2', 'avx_vnni', 'amx_tile', 'amx_int8', 'amx_bf16', 'avx512_fp16']
    return dict(model_name=names[0] if names else None, logical_cpus=len(names), flags={f: f in flags for f in interesting})
