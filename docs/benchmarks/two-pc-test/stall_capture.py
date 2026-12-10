"""What the datagrams of a ring of two did while a link stopped (PERF-338). Reads the pcap files of `tcpdump -i any -s 96 -C 100 -W 3 -w FILE udp portrange 47000-47100` (Linux cooked capture, version 2) and
prints, for the last SECONDS of the capture, what left and what arrived in each direction: the datagrams' kind (0 data, 1 acknowledgement), their sequence numbers and the acknowledgement each one carries (the link's
header is authenticated, not encrypted).

python stall_capture.py [--seconds 6] FILE...
"""

import argparse
import collections
import struct


def packets(path):
    with open(path, 'rb') as f:
        head = f.read(24)
        magic = head[:4]
        order = '<' if magic in (b'\xd4\xc3\xb2\xa1', b'\x4d\x3c\xb2\xa1') else '>'
        nano = magic in (b'\x4d\x3c\xb2\xa1', b'\xa1\xb2\x3c\x4d')
        link = struct.unpack(order + 'I', head[20:24])[0]
        assert link == 276, 'expected a cooked capture of version 2 (link type 276), found %d' % link
        while True:
            record = f.read(16)
            if len(record) < 16:
                return
            sec, frac, kept, size = struct.unpack(order + 'IIII', record)
            data = f.read(kept)
            if len(data) < 20 + 20 + 8 + 17:
                continue
            outgoing = data[10] == 4
            ip = data[20:]
            if ip[0] >> 4 != 4 or ip[9] != 17:
                continue
            udp = ip[(ip[0] & 15) * 4:]
            sport, dport, length = struct.unpack('!HHH', udp[:6])
            body = udp[8:]
            if len(body) < 17:
                continue
            kind = body[0]
            seq, ack = struct.unpack('<QQ', body[1:17])
            yield sec + frac / (1e9 if nano else 1e6), outgoing, sport, dport, kind, seq, ack, length - 8


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('files', nargs='+')
    p.add_argument('--seconds', type=float, default=6.0)
    a = p.parse_args()
    files = []
    for path in a.files:
        first = next(packets(path), None)
        if first:
            files.append((first[0], path))
    files.sort()
    last = 0.0
    for _, path in files:
        for row in packets(path):
            last = max(last, row[0])
    window, before = [], collections.deque(maxlen=40)
    total = 0
    for _, path in files:
        for row in packets(path):
            total += 1
            if row[0] >= last - a.seconds:
                window.append(row)
            else:
                before.append(row)
    print('%d datagrams read; %d in the last %.1f s' % (total, len(window), a.seconds))
    by = collections.defaultdict(list)
    for row in window:
        by[(row[2], row[3], 'left' if row[1] else 'arrived', row[4])].append(row)
    for key in sorted(by):
        rows = by[key]
        seqs = [r[5] for r in rows]
        acks = [r[6] for r in rows]
        print('%d -> %d %-7s %s: %6d datagrams, %5d distinct numbers (%d to %d), acknowledgements carried %d to %d, sizes %d to %d, from %.3f to %.3f s before the end' % (
            key[0], key[1], key[2], 'data' if key[3] == 0 else 'ack ', len(rows), len(set(seqs)), min(seqs), max(seqs), min(acks), max(acks), min(r[7] for r in rows), max(r[7] for r in rows),
            last - rows[0][0], last - rows[-1][0]))
    print('--- the last datagrams before the window:')
    for r in list(before)[-12:]:
        print('  %.6f %d -> %d %s %s number %d ack %d size %d' % (last - r[0], r[2], r[3], 'left   ' if r[1] else 'arrived', 'data' if r[4] == 0 else 'ack ', r[5], r[6], r[7]))
    print('--- the last datagrams of all:')
    for r in window[-30:]:
        print('  %.6f %d -> %d %s %s number %d ack %d size %d' % (last - r[0], r[2], r[3], 'left   ' if r[1] else 'arrived', 'data' if r[4] == 0 else 'ack ', r[5], r[6], r[7]))


if __name__ == '__main__':
    main()
