"""PERF-366: the coding tasks with thinking written with drawn tokens (make_scenarios.py --variants drawn --think --mixed --tokens 8192, the 25 tasks PERF-362 reached, in its order), against PERF-362's
greedy answers to the same prompts (run-2026-12-07-thinking/node0-reduced.json): whether the thinking ended (`</think>` written) within 8,192 tokens, after how many, whether its end goes round in a loop (the
most frequent 20-token run in the last 2,000 tokens occurs 10 times or more: PERF-362's measure), and the speed (another launch and other text: compared, not paired).

    D:/mesh-moe-scratch/qwen-ref-venv/Scripts/python.exe -I docs/benchmarks/qwen36-coding/read_long_drawn.py RESULTS_FOLDER [OUT.json]

RESULTS_FOLDER holds ring-*-N.json, one a node (the launcher's results/); the nodes must agree on every token. Needs the pinned tokenizer in .local-lab/qwen36/download (for `</think>`)."""
import collections
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GREEDY = HERE / 'run-2026-12-07-thinking' / 'node0-reduced.json'


def tail_repeats(tokens, tail=2000, run=20):
    """How often the most frequent `run`-token run occurs in the last `tail` tokens (overlapping)."""
    end = tokens[-tail:]
    counts = collections.Counter(tuple(end[i:i + run]) for i in range(len(end) - run + 1))
    return counts.most_common(1)[0][1] if counts else 0


def measures(tokens, think_end):
    finished = think_end in tokens
    return dict(written=len(tokens) - 1, thinking_finished=finished, thinking_tokens=tokens.index(think_end) if finished else len(tokens),
                answer_tokens=len(tokens) - tokens.index(think_end) - 1 if finished else 0, tail_top_20gram_repeats=tail_repeats(tokens))


def main(folder, out=None):
    from tokenizers import Tokenizer
    think_end = Tokenizer.from_file(str(ROOT / '.local-lab' / 'qwen36' / 'download' / 'tokenizer.json')).token_to_id('</think>')
    nodes = sorted(Path(folder).glob('ring-*-[0-9]*.json'), key=lambda p: int(p.stem.rsplit('-', 1)[1]))
    results = [{s['name']: s for s in json.loads(p.read_text())['scenarios']} for p in nodes]
    disagree = [n for n in results[0] if any(r.get(n, {}).get('tokens') != results[0][n]['tokens'] for r in results[1:])]
    greedy = {s['task']: s for s in json.loads(GREEDY.read_text())['scenarios']}
    # PERF-362's own measures, computed again here from its tokens: the same numbers or this reading is wrong
    for task, s in greedy.items():
        again = measures(s['tokens'], think_end)
        assert (again['thinking_finished'], again['thinking_tokens'], again['tail_top_20gram_repeats']) == (s['thinking_finished'], s['thinking_tokens'], s['tail_top_20gram_repeats']), task
    rows = []
    print('%d nodes; %d drawn answers; the nodes disagree on %d' % (len(results), len(results[0]), len(disagree)))
    print('%-22s | %-34s | %-34s' % ('task', 'greedy (PERF-362): ended at, loop, tok/s', 'drawn: ended at, loop, tok/s'))
    for name, s in results[0].items():
        task = name.split('.', 1)[1]
        g = greedy.get(task)
        d = dict(measures(s['tokens'], think_end), tokens_per_second=s['tokens_per_second'], seed=(s.get('sample') or {}).get('seed'))
        row = dict(task=task, drawn=d, greedy=None if g is None else dict(written=g['written'], thinking_finished=g['thinking_finished'], thinking_tokens=g['thinking_tokens'],
                                                                         tail_top_20gram_repeats=g['tail_top_20gram_repeats'], tokens_per_second=g['tokens_per_second']))
        rows.append(row)

        def say(m):
            return '%-9s %-14s %5.1f' % (m['thinking_tokens'] if m['thinking_finished'] else 'not ended', 'LOOP (%d)' % m['tail_top_20gram_repeats'] if m['tail_top_20gram_repeats'] >= 10 else '-', m['tokens_per_second'])
        print('%-22s | %-34s | %-34s' % (task, say(row['greedy']) if g else 'not reached', say(d)))
    both = [r for r in rows if r['greedy']]

    def count(way, key):
        return sum(bool(r[way][key]) if key == 'thinking_finished' else r[way][key] >= 10 for r in both)
    summary = dict(nodes=len(results), nodes_disagree=disagree, tasks=len(rows), compared=len(both),
                   greedy=dict(thinking_ended=count('greedy', 'thinking_finished'), loops=count('greedy', 'tail_top_20gram_repeats'),
                               tokens_per_second_median=statistics.median(r['greedy']['tokens_per_second'] for r in both)),
                   drawn=dict(thinking_ended=count('drawn', 'thinking_finished'), loops=count('drawn', 'tail_top_20gram_repeats'),
                              tokens_per_second_median=statistics.median(r['drawn']['tokens_per_second'] for r in both),
                              thinking_tokens_of_the_ended=sorted(r['drawn']['thinking_tokens'] for r in rows if r['drawn']['thinking_finished'])),
                   rows=rows)
    for way in ('greedy', 'drawn'):
        print('%s: the thinking ended in %d of %d, a loop at the end in %d; median %.1f tokens a second' % (way, summary[way]['thinking_ended'], len(both), summary[way]['loops'], summary[way]['tokens_per_second_median']))
    if out:
        Path(out).write_text(json.dumps(summary, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main(*sys.argv[1:])
