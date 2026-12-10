"""Reads the result of the teacher-forced check (`docs/benchmarks/qwen36-teacher-forced.py`, `teacher.json`) by the rules written in README.md before the first run ("The loops against the original code").

    D:/mesh-moe-scratch/qwen-ref-venv/Scripts/python.exe -I docs/benchmarks/qwen36-coding/read_teacher.py TEACHER_JSON [--out FILE]

Per sequence: where the loop starts (the longest periodic tail of what the ring wrote: the earliest L with written[i] == written[i + P] for every i from L on, for the period P that gives the earliest L, at least
three periods long), the agreement before it, in the 200 tokens just before it and inside it, the positions where the ring's token is unlikely for the original model (under 1 percent), agreement by band, and the
reading the rules give."""
import json
import math
import statistics
import sys
from pathlib import Path

LEAD = 200
UNLIKELY = math.log(0.01)


def periodic_tail(tokens, longest_period=1000):
    n, best = len(tokens), (len(tokens), None)
    for p in range(1, min(longest_period, n // 3) + 1):
        i = n - p - 1
        while i >= 0 and tokens[i] == tokens[i + p]:
            i -= 1
        start = i + 1
        if n - start >= 3 * p and start < best[0]:
            best = (start, p)
    return best


def read(seq):
    w, rank, lp = seq['written'], seq['rank'], seq['lp_ours']
    n = len(w)
    start, period = periodic_tail(w)
    agree = [r == 0 for r in rank]

    def share(a, b):
        part = agree[max(a, 0):b]
        return dict(positions=len(part), agree=sum(part))
    unlikely = [j for j in range(n) if lp[j] < UNLIKELY]
    disagreements = [dict(at=j, ring_p=round(math.exp(lp[j]), 4), original_top=seq['top'][j], original_p=round(math.exp(seq['lp_top'][j]), 4)) for j in range(n) if not agree[j]]
    row = dict(name=seq['name'], written=n, loop_start=start if period else None, period=period, before_loop=share(0, start), lead=share(start - LEAD, start), inside_loop=share(start, n) if period else None,
               ring_p_inside_loop_median=round(statistics.median(math.exp(x) for x in lp[start:]), 4) if period else None, unlikely_under_1_percent=unlikely,
               bands=seq['summary']['bands'], disagreements=disagreements)
    # the rules of README.md, in their order
    first, last = row['bands'][0], row['bands'][-1]
    health = not unlikely and (last['agree'] / last['positions']) >= (first['agree'] / first['positions']) - 0.02
    if not period:
        loop = 'no periodic tail found'
    elif row['inside_loop']['agree'] < 0.99 * row['inside_loop']['positions']:
        loop = 'held by the ring: the original model would leave the loop'
    elif row['lead']['agree'] < row['lead']['positions']:
        loop = 'held by the original model too, but the way in differs from the original at %d of the %d positions before it: whether the original enters it is not settled' % (
            row['lead']['positions'] - row['lead']['agree'], row['lead']['positions'])
    else:
        loop = 'the original model enters and holds it from the same text: the loop is the model\'s under greedy choice'
    row.update(engine_health='no sign of a fault at long positions' if health else 'a fault at long positions is suspected', loop_reading=loop)
    return row


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    data = json.loads(Path(args[0]).read_text(encoding='utf-8'))
    rows = [read(s) for s in data['sequences']]
    for r in rows:
        print('%s: loop from %s (period %s); agree before %d/%d, lead %d/%d, inside %s; unlikely %d; median ring p inside %s\n  %s; %s' % (
            r['name'], r['loop_start'], r['period'], r['before_loop']['agree'], r['before_loop']['positions'], r['lead']['agree'], r['lead']['positions'],
            '%d/%d' % (r['inside_loop']['agree'], r['inside_loop']['positions']) if r['inside_loop'] else '-', len(r['unlikely_under_1_percent']), r['ring_p_inside_loop_median'], r['engine_health'], r['loop_reading']))
    if '--out' in args:
        Path(args[args.index('--out') + 1]).write_text(json.dumps(dict(schema='qwen36-teacher-reading-v1', rows=rows), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
