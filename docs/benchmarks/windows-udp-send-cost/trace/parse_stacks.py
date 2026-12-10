"""PERF-295: read the sampled-profile events of the test programs, with their kernel stacks, out of the text dump of the trace."""
import re
import pickle

wanted = {}   # (timestamp, thread) -> index of the sample
samples = []
pat_s = re.compile(r'^\s*SampledProfile,\s*(\d+),\s*(\S+) \(\s*(\d+)\),\s*(\d+),\s*(0x[0-9a-f]+),\s*(\d+),\s*([^,]*),\s*([^,]*),')
with open('lean_dump.txt', encoding='utf-8', errors='replace') as f:
    started = False
    for line in f:
        if not started:
            started = line.startswith('EndHeader')
            continue
        s = line.lstrip()
        if s.startswith('SampledProfile,'):
            m = pat_s.match(line)
            if not m:
                continue
            ts, proc, pid, tid, pc, cpu, start, leaf = m.groups()
            if proc.startswith('tr_'):
                wanted[(int(ts), int(tid))] = len(samples)
                samples.append(dict(proc=proc, pid=int(pid), tid=int(tid), cpu=int(cpu), leaf=leaf.strip(), pc=pc, frames=[]))
        elif s.startswith('Stack,'):
            parts = s.split(',')
            if len(parts) < 6:
                continue
            key = (int(parts[1]), int(parts[2]))
            idx = wanted.get(key)
            if idx is not None:
                samples[idx]['frames'].append(parts[5].strip())
pickle.dump(samples, open('samples.pkl', 'wb'))
print(len(samples), 'samples of the test programs')
