"""Reads the result of the Lightning draft-layer measurement (`ring-mtp-1-0.json`, written by `nemotron-mtp-acceptance`) and prints what it says: per prompt and overall, the share of positions where the draft layer's chain is right to each depth, the
conditional chance of each step, the mean tokens a verification step gives, and then what that would be worth on the real ring (DERIVED, not measured: the pass cost is the ring's measured one-row pass and extra row, the draft cost is the derived
2.3 ms a draft). Run: python .local-lab/nemotron-mtp/summarize.py RESULT.json"""
import json
from pathlib import Path
import sys

PASS_ONE_ROW_MS = 17.7        # PERF-218: the ring's pass of one row on the AVX-512 integer kernel
EXTRA_ROW_MS = 9.6            # PERF-219/221: a clean extra row of a verification pass (compute 6.2, exchange 3.0, rollback ~0.7 at 4 rows)
DRAFT_MS = 2.3                # derived (PERF-225 plan): one step of the draft layer on the ring (attention + a mixture-of-experts layer + the head)
TARGET = 70.0


def table(res):
    depth = res['depth']
    print('depth %d, integer stack: %s, positions scored: %d' % (depth, res['integer_stack'], res['positions']))
    print('  %-16s %9s %s %s' % ('prompt', 'positions', ' '.join('d%d' % (j + 1) for j in range(depth)), 'tokens/step'))
    for pr in res['prompts']:
        n = max(pr['positions'], 1)
        print('  %-16s %9d %s %11.2f' % (pr['name'], pr['positions'], ' '.join('%.2f' % (c / n) for c in pr['chain']), pr['mean_tokens_a_step']))
    n = max(res['positions'], 1)
    print('  %-16s %9d %s %11.2f' % ('ALL', res['positions'], ' '.join('%.2f' % (c / n) for c in res['chain']), res['mean_tokens_a_step']))
    print('  conditional chance of each step: ' + ' '.join('%.2f' % c for c in res['conditional']))


def worth(res):
    n = max(res['positions'], 1)
    shares = [c / n for c in res['chain']]
    print('\nDERIVED on the ring (pass %.1f ms + %.1f ms a row, %.1f ms a draft), tokens a second by the depth of the chain used:' % (PASS_ONE_ROW_MS, EXTRA_ROW_MS, DRAFT_MS))
    best = (0.0, 0)
    for d in range(0, len(shares) + 1):
        tokens = 1 + sum(shares[:d])
        ms = PASS_ONE_ROW_MS + EXTRA_ROW_MS * d + DRAFT_MS * d
        rate = 1000 * tokens / ms
        best = max(best, (rate, d))
        print('  depth %d: %.2f tokens a step, %.1f ms a step -> %.1f tokens/s%s' % (d, tokens, ms, rate, '   (no draft)' if d == 0 else ''))
    print('  best: %.1f tokens/s at depth %d; the target is %.0f (the plain ring is %.1f)' % (best[0], best[1], TARGET, 1000 / PASS_ONE_ROW_MS))


if __name__ == '__main__':
    res = json.loads(Path(sys.argv[1]).read_text())
    table(res)
    worth(res)
