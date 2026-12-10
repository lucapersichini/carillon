"""PERF-295: where the sending thread's CPU samples are, by driver module, with the kernel stacks."""
import pickle
import collections

samples = pickle.load(open('samples.pkl', 'rb'))


def mod(frame):
    return frame.split('!')[0].strip() if '!' in frame else frame


by_proc = collections.defaultdict(list)
for s in samples:
    by_proc[s['proc']].append(s)

for proc, ss in sorted(by_proc.items()):
    threads = collections.Counter(s['tid'] for s in ss)
    print(f"\n===== {proc}: {len(ss)} samples; threads (tid: samples) {threads.most_common(4)}")
    sender = threads.most_common(1)[0][0]
    mine = [s for s in ss if s['tid'] == sender]
    n = len(mine)
    # kernel samples: the leaf is in a kernel module
    inclusive = collections.Counter()
    leaf = collections.Counter()
    for s in mine:
        mods = {mod(f) for f in s['frames']} | {mod(s['leaf'])}
        for m in mods:
            inclusive[m] += 1
        leaf[mod(s['leaf'])] += 1
    print(f"  sender thread {sender}: {n} samples. Share of samples with this module ANYWHERE in the stack (inclusive), and as the leaf (where the CPU was):")
    for m, c in inclusive.most_common(22):
        print(f"    {m:28s} inclusive {c / n * 100:5.1f} %   leaf {leaf.get(m, 0) / n * 100:5.1f} %")
    # what called the hottest kernel leaf: the first frame, going outward, that is not ntoskrnl
    callers = collections.Counter()
    for s in mine:
        if mod(s['leaf']) != 'ntoskrnl.exe':
            continue
        chain = [mod(f) for f in s['frames']]
        c = next((x for x in chain if x not in ('ntoskrnl.exe',) and not x.startswith('ntkrnl')), 'only ntoskrnl')
        callers[c] += 1
    tot = sum(callers.values())
    print(f"  when the CPU was inside ntoskrnl itself ({tot} samples), the nearest caller outside it was:")
    for m, c in callers.most_common(10):
        print(f"    {m:28s} {c / tot * 100:5.1f} %")
    # hottest leaf addresses inside ntoskrnl (to see whether one routine dominates)
    addrs = collections.Counter(s['pc'] for s in mine if mod(s['leaf']) == 'ntoskrnl.exe')
    print("  hottest leaf addresses in ntoskrnl (address: share of the thread's samples):", [(a, round(c / n * 100, 1)) for a, c in addrs.most_common(6)])
