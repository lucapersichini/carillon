"""PERF-365: the paired run of greedy and drawn tokens on the ring of 16 (make_scenarios.py --variants default,drawn --think --mixed --paired --gigabit), read from the nodes' results.

    python -I read_drawn.py RESULTS_FOLDER MANIFEST [OUT.json]

RESULTS_FOLDER holds ring-*-N.json, one a node (the launcher's results/); MANIFEST is the scenarios-manifest.json of the run. For each task, the greedy answer (`default`) and the drawn one (`drawn`, written
one after the other, the order mirrored every other task): tokens a second as the node times them (the answer's first token, which comes with the prompt's read, left out), the tokens a round of writing
(a round reads the drafts and writes the ones taken and one more), how many drafts a round read and how many of them were taken, and whether the answer ended. The nodes must agree on every token.
Speed is compared within each task (drawn / greedy), so that a slow stretch of the launch falls on both (PERF-309)."""
import json
import statistics
import sys
from pathlib import Path


def rounds_of(result):
    """(rounds, tokens written by them, drafts read, drafts taken) from the rounds by the drafts they read."""
    rounds = tokens = read = 0
    for drafts, r in result['by_drafts'].items():
        rounds += r['rounds']
        tokens += r['tokens']
        read += int(drafts) * r['rounds']
    return rounds, tokens, read, tokens - rounds


def main(folder, manifest_path, out=None):
    nodes = sorted(Path(folder).glob('ring-*-[0-9]*.json'), key=lambda p: int(p.stem.rsplit('-', 1)[1]))
    results = [{s['name']: s for s in json.loads(p.read_text())['scenarios']} for p in nodes]
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    names = [e['scenario'] for e in manifest['entries']]
    done = [n for n in names if n in results[0]]
    disagree = [n for n in done if any(r.get(n, {}).get('tokens') != results[0][n]['tokens'] for r in results[1:])]
    print('%d nodes; %d of %d scenarios written; the nodes disagree on %d' % (len(results), len(done), len(names), len(disagree)))
    tasks = []
    for entry in manifest['entries']:
        if entry['variant'] == 'default' and entry['task'] not in tasks:
            tasks.append(entry['task'])
    rows, ratios, per_round = [], [], []
    print('%-22s %22s %22s %7s' % ('task', 'greedy: tok/s, a round, drafts taken', 'drawn: tok/s, a round, drafts taken', 'drawn/greedy'))
    for task in tasks:
        g, d = results[0].get('default.' + task), results[0].get('drawn.' + task)
        if g is None or d is None:
            continue
        row = dict(task=task)
        for name, r in (('greedy', g), ('drawn', d)):
            rounds, tokens, read, taken = rounds_of(r)
            row[name] = dict(tokens_per_second=r['tokens_per_second'], written=r['written'], ended=r['stopped'], rounds=rounds, tokens_a_round=tokens / rounds if rounds else None,
                             drafts_read=read, drafts_taken=taken, taken_share=taken / read if read else None, copied=r.get('copied'), decode_ms_p50=r['decode_ms']['p50'])
        row['ratio'] = d['tokens_per_second'] / g['tokens_per_second']
        ratios.append(row['ratio'])
        per_round.append(row['drawn']['tokens_a_round'] / row['greedy']['tokens_a_round'])
        rows.append(row)
        print('%-22s %9.1f %5.2f %5.1f%% %9.1f %5.2f %5.1f%% %8.3f%s' % (task, row['greedy']['tokens_per_second'], row['greedy']['tokens_a_round'], 100 * row['greedy']['taken_share'],
                                                                     row['drawn']['tokens_per_second'], row['drawn']['tokens_a_round'], 100 * row['drawn']['taken_share'], row['ratio'],
                                                                     '' if not (row['greedy']['ended'] or row['drawn']['ended']) else '  ended: %s' % ','.join(k for k in ('greedy', 'drawn') if row[k]['ended'])))

    def totals(name):
        written = sum(r[name]['written'] for r in rows)
        seconds = sum(r[name]['written'] / r[name]['tokens_per_second'] for r in rows)
        read, taken = sum(r[name]['drafts_read'] for r in rows), sum(r[name]['drafts_taken'] for r in rows)
        tokens, rounds = sum(r[name]['tokens_a_round'] * r[name]['rounds'] for r in rows), sum(r[name]['rounds'] for r in rows)
        return dict(written=written, seconds=seconds, tokens_per_second=written / seconds, drafts_read=read, drafts_taken=taken, taken_share=taken / read, tokens_a_round=tokens / rounds,
                    ended=sum(r[name]['ended'] for r in rows))
    summary = dict(tasks=len(rows), nodes=len(results), nodes_disagree=disagree, greedy=totals('greedy'), drawn=totals('drawn'),
                   ratio_median=statistics.median(ratios), ratio_range=[min(ratios), max(ratios)], drawn_slower_in=sum(r < 1 for r in ratios),
                   tokens_a_round_ratio_median=statistics.median(per_round), rows=rows)
    for name in ('greedy', 'drawn'):
        t = summary[name]
        print('%s: %d tokens in %.0f s of writing, %.1f tokens a second; %.2f tokens a round; drafts taken %d of %d (%.1f %%); %d answers ended'
              % (name, t['written'], t['seconds'], t['tokens_per_second'], t['tokens_a_round'], t['drafts_taken'], t['drafts_read'], 100 * t['taken_share'], t['ended']))
    print('drawn / greedy within each task: median %.3f (%.3f to %.3f), drawn slower in %d of %d; tokens a round, median ratio %.3f'
          % (summary['ratio_median'], *summary['ratio_range'], summary['drawn_slower_in'], len(rows), summary['tokens_a_round_ratio_median']))
    if out:
        Path(out).write_text(json.dumps(summary, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main(*sys.argv[1:])
