"""What one UDP datagram costs the system with nothing of the project in it: send and receive on the loopback, one thread, timed apart (median of rounds of 2,000).

python udp-send-cost.py [--bytes 1378] [--segments 1] [--together]

--segments N sends N datagrams of --bytes each; --together asks the system to cut ONE send of them all into those datagrams (Windows: UDP_SEND_MSG_SIZE; Linux: UDP_SEGMENT).
"""
import argparse
import socket
import sys
import statistics
import time

p = argparse.ArgumentParser()
p.add_argument("--bytes", type=int, default=1378)
p.add_argument("--segments", type=int, default=1)
p.add_argument("--together", action="store_true")
p.add_argument("--rounds", type=int, default=15)
p.add_argument("--per-round", type=int, default=2000)
p.add_argument("--host", default="127.0.0.1", help="the address both sockets use; this PC's own network address makes the system treat the datagram as for that card")
a = p.parse_args()

receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
receiver.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
receiver.bind((a.host, 0))
sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sender.bind((a.host, 0))
sender.connect(receiver.getsockname())
data, buffer = bytes(a.bytes), bytearray(65536)
if a.together:
    # one send of all the datagrams: the system cuts it (IPPROTO_UDP 17; Windows option 2, UDP_SEND_MSG_SIZE; Linux option 103, UDP_SEGMENT)
    sender.setsockopt(17, 2 if sys.platform == "win32" else 103, a.bytes)
    data = bytes(a.bytes * a.segments)
sends, receives, empty = [], [], []
for _ in range(a.rounds):
    sent = received = 0
    for _ in range(a.per_round):
        start = time.perf_counter_ns()
        for _ in range(1 if a.together else a.segments):
            sender.send(data)
        middle = time.perf_counter_ns()
        for _ in range(a.segments):
            got = receiver.recv_into(buffer)
            assert got == a.bytes, got
        end = time.perf_counter_ns()
        sent += middle - start
        received += end - middle
    sends.append(sent / a.per_round / 1e3)
    receives.append(received / a.per_round / 1e3)
print("%d datagram(s) of %d bytes%s to %s: sending %.1f us (rounds %.1f to %.1f), receiving %.1f us" % (a.segments, a.bytes, " in one call" if a.together else "", "the loopback" if a.host.startswith("127.") else "this PC's own address", statistics.median(sends), min(sends), max(sends), statistics.median(receives)))
