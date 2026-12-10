"""Looks for what a path never delivers (PERF-338): UDP sockets of one process send bursts of datagrams of random bytes and send again, BYTE FOR BYTE, whatever did not arrive, as a reliable link does. A datagram
still missing after many identical sendings is kept for inspection; the run then ends. With --both the two sockets send to each other at once. With --heartbeat a second pair of sockets (ports + 10) sends one small
datagram every 100 ms in a thread of its own and says when none arrived for a second, and when they arrive again: whether a stop takes only one flow or the whole path.
With --ring-header the datagrams start as the ring's do (a kind byte 0, the number, an acknowledgement) and a 33-byte datagram of kind 1 follows each burst.

python udp_probe.py SENDER_ADDRESS RECEIVER_ADDRESS [--datagrams 1000000] [--size 1469] [--burst 8] [--tries 100] [--port 47200] [--both] [--heartbeat] [--after SECONDS] [--ring-header] [--second-port N] [--keep OUT.bin]
"""

import argparse
import os
import select
import socket
import struct
import threading
import time


def checksum(src, dst, sport, dport, payload):
    """The UDP checksum the datagram carries over IPv4 (0xFFFF stands for a computed zero)."""
    data = socket.inet_aton(src) + socket.inet_aton(dst) + struct.pack('!BBH', 0, 17, 8 + len(payload)) + struct.pack('!HHHH', sport, dport, 8 + len(payload), 0) + payload
    if len(data) % 2:
        data += b'\0'
    total = sum(struct.unpack('!%dH' % (len(data) // 2), data))
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return (~total & 0xFFFF) or 0xFFFF


def pair(addresses, ports):
    """Two sockets connected to each other."""
    made = []
    for address, port in zip(addresses, ports):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind((address, port))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        made.append(s)
    for i, s in enumerate(made):
        s.connect((addresses[1 - i], ports[1 - i]))
        s.setblocking(False)
    return made


def drain(s):
    while True:
        try:
            yield s.recv(65536)
        except (BlockingIOError, ConnectionError, OSError):
            return


def heartbeat(addresses, ports, stop, started):
    sockets = pair(addresses, ports)
    last, silent, sent, got = time.time(), False, 0, 0
    while not stop.is_set():
        try:
            sockets[0].send(struct.pack('<Q', sent) + os.urandom(24))
        except OSError as error:
            print('heartbeat: send failed: %s' % error, flush=True)
        sent += 1
        time.sleep(0.1)
        arrived = len(list(drain(sockets[1])))
        got += arrived
        now = time.time()
        if arrived:
            if silent:
                print('heartbeat: arriving again at %.1f s' % (now - started), flush=True)
            last, silent = now, False
        elif not silent and now - last > 1.0:
            silent = True
            print('heartbeat: nothing arrived since %.1f s' % (last - started), flush=True)
    print('heartbeat: %d sent, %d arrived' % (sent, got), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sender')
    p.add_argument('receiver')
    p.add_argument('--datagrams', type=int, default=1_000_000, help='in all, both ways together')
    p.add_argument('--size', type=int, default=1469)
    p.add_argument('--burst', type=int, default=8)
    p.add_argument('--tries', type=int, default=100)
    p.add_argument('--port', type=int, default=47200)
    p.add_argument('--both', action='store_true')
    p.add_argument('--heartbeat', action='store_true')
    p.add_argument('--after', type=float, default=0.0, help='keep the heartbeat this many seconds after the run')
    p.add_argument('--ring-header', action='store_true')
    p.add_argument('--second-port', type=int, help='port of the receiver (that of the sender plus one unless given)')
    p.add_argument('--keep')
    a = p.parse_args()
    addresses = (a.sender, a.receiver)
    ports = (a.port, a.second_port or a.port + 1)
    sockets = pair(addresses, ports)
    ways = (0, 1) if a.both else (0,)
    pool = os.urandom(1 << 22)
    number, resent, kept, started = 0, 0, [], time.time()
    stop = threading.Event()
    beat = None
    if a.heartbeat:
        beat = threading.Thread(target=heartbeat, args=(addresses, (a.port + 10, a.port + 11), stop, started))
        beat.start()
    while number < a.datagrams and not kept:
        waiting = [{}, {}]
        for way in ways:
            for _ in range(a.burst):
                at = (number * 104729) % (len(pool) - a.size)
                if a.ring_header:
                    waiting[way][number] = struct.pack('<BQQ', 0, number, number) + pool[at:at + a.size - 17]
                else:
                    waiting[way][number] = struct.pack('<Q', number) + pool[at:at + a.size - 8]
                number += 1
        tries, wait = 0, 0.002

        def send():
            for way in ways:
                for d in waiting[way].values():
                    try:
                        sockets[way].send(d)
                    except OSError:
                        pass

        send()
        if a.ring_header:
            for way in ways:
                try:
                    sockets[way].send(struct.pack('<BQQ', 1, number, number) + pool[number % 4096:number % 4096 + 16])
                except OSError:
                    pass
        while any(waiting):
            readable = select.select(sockets, [], [], wait)[0]
            for s in readable:
                way = 1 - sockets.index(s)
                for got in drain(s):
                    if a.ring_header and (len(got) < 17 or got[0] != 0):
                        continue
                    n = struct.unpack_from('<Q', got, 1 if a.ring_header else 0)[0]
                    if n in waiting[way]:
                        assert got == waiting[way][n], 'a datagram arrived changed'
                        del waiting[way][n]
            if readable:
                continue
            tries += 1
            if tries >= a.tries:
                for way in ways:
                    for n, d in list(waiting[way].items())[:3]:
                        c = checksum(addresses[way], addresses[1 - way], ports[way], ports[1 - way], d)
                        print('NEVER delivered after %d identical sendings, at %.1f s: way %d, number %d, UDP checksum 0x%04x' % (a.tries, time.time() - started, way, n, c), flush=True)
                    print('way %d: %d of the burst missing' % (way, len(waiting[way])), flush=True)
                    kept.extend(waiting[way].values())
                break
            resent += sum(map(len, waiting))
            send()
            wait = min(wait * 1.5, 0.05)
    took = time.time() - started
    print('%s <-> %s, %s, bursts of %d: %d datagrams of %d bytes in %.0f s, %d sent again, %d never delivered' % (a.sender, a.receiver, 'both ways at once' if a.both else 'one way', a.burst, number, a.size, took, resent, len(kept)))
    if beat:
        time.sleep(a.after)
        stop.set()
        beat.join()
    if a.keep and kept:
        with open(a.keep, 'wb') as f:
            f.write(b''.join(kept))


if __name__ == '__main__':
    main()
