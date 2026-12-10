#!/usr/bin/env python3
"""Discrete-event model of several users sharing the owners of a ring (ADR 0096 study; no model weights, no network).

Each user generates tokens one after the other. A token is `layers` layers and then the vocabulary head. A layer is: the query, key and value rows asked from the
first `qkv_owners` owners, a stretch of local work, the eight chosen experts asked from the owners that hold them (one request per owner), a stretch of local
work. An owner is one server that works through the calls that reach it in arrival order (every call streams its weights from memory, so two calls do not
overlap). What the policies change is only how an owner chooses what to serve next and what a call costs:

  fifo     calls in arrival order, an expert call costs its service time;
  group    when an owner starts an expert call it also takes every queued call for the same expert (from other users) and serves them in one pass, at the cost
           measured on the nodes' AMD cores for that many tokens (PERF-136: two tokens cost 1.26 calls, four 1.84, eight 3.31);
  ideal    as `group` with the cost the laptop suggested before the nodes were measured: two tokens for the price of one, then in step with the tokens.

The free numbers are fitted to what was measured on four nodes (PERF-108: tokens per second of each user for one to four users) and to how often real routing
repeats an expert across tokens (PERF-105: 15.0, 25.5 and 38.5 distinct experts for 2, 4 and 8 tokens); the prediction for a ring of sixteen then comes from the
same numbers, with the local work set so that one user makes the 47.7 tokens per second of PERF-134. All times are milliseconds.
"""
import argparse
import heapq
import itertools
import json
import math
import random
import statistics as st

# What PERF-105 measured on real routing: distinct experts asked per layer step for 2, 4 and 8 sessions of eight experts each.
DISTINCT_MEASURED = {2: 15.0, 4: 25.5, 8: 38.5}
# What PERF-108 measured on four nodes: tokens per second of each user for one to four users.
TPS_MEASURED_4 = {1: 21.96, 2: 17.43, 3: 14.60, 4: 12.62}


def popularity(experts, alpha):
    """Relative chance of each expert of a layer to be chosen: a power law with exponent `alpha` (0 is uniform routing)."""
    return [1.0 / (rank + 1) ** alpha for rank in range(experts)]


def choose(rng, weights, count):
    """`count` distinct experts, each draw proportional to the weights left (the top-k of a softmax is close to this)."""
    left = list(range(len(weights)))
    w = list(weights)
    picked = []
    for _ in range(count):
        x = rng.random() * sum(w)
        acc = 0.0
        j = 0
        for j, wj in enumerate(w):
            acc += wj
            if x <= acc:
                break
        picked.append(left.pop(j))
        w.pop(j)
    return picked


def distinct_after(alpha, tokens, experts=64, top=8, trials=2000, seed=1):
    rng = random.Random(seed)
    weights = popularity(experts, alpha)
    total = 0
    for _ in range(trials):
        seen = set()
        for _ in range(tokens):
            seen.update(choose(rng, weights, top))
        total += len(seen)
    return total / trials


def fit_alpha():
    """The exponent whose distinct-expert counts are closest to the measured ones."""
    best = None
    for a in [i * 0.1 for i in range(0, 21)]:
        err = sum((distinct_after(a, t, trials=600) - d) ** 2 for t, d in DISTINCT_MEASURED.items())
        if best is None or err < best[0]:
            best = (err, a)
    return best[1], {t: round(distinct_after(best[1], t), 1) for t in DISTINCT_MEASURED}


# Measured on the nodes' AMD cores (PERF-136: `split12-bench --expert-tokens`, 4 threads, experts read from memory, median of three nodes): the time of a call
# with k tokens against the time of a call with one.
MEASURED_RATIO = {1: 1.00, 2: 1.26, 4: 1.84, 8: 3.31, 12: 4.98}


def measured_ratio(k):
    """The time of one pass for `k` tokens of an expert in units of the pass for one token, interpolated between the measured points."""
    points = sorted(MEASURED_RATIO)
    if k >= points[-1]:
        slope = (MEASURED_RATIO[points[-1]] - MEASURED_RATIO[points[-2]]) / (points[-1] - points[-2])
        return MEASURED_RATIO[points[-1]] + slope * (k - points[-1])
    for lo, hi in zip(points, points[1:]):
        if lo <= k <= hi:
            return MEASURED_RATIO[lo] + (MEASURED_RATIO[hi] - MEASURED_RATIO[lo]) * (k - lo) / (hi - lo)
    return float(k)


def cost_of_tokens(policy, service, k):
    """Time an owner takes to serve `k` tokens of one expert in one pass."""
    if k == 1:
        return service
    if policy == 'group':
        return service * measured_ratio(k)
    if policy == 'ideal':
        # The reading the laptop suggested before the nodes were measured: two tokens for the price of one, then in step with the tokens.
        return service * math.ceil(k / 2)
    return service * k


class Sim:
    def __init__(self, p, users, policy, seed=1):
        self.p, self.users, self.policy = p, users, policy
        self.rng = random.Random(seed)
        self.weights = popularity(p['experts_per_layer'], p['alpha'])
        self.now = 0.0
        self.events = []
        self.seq = itertools.count()
        n = p['owners']
        self.queue = [[] for _ in range(n)]
        self.busy = [False] * n
        self.busy_time = [0.0] * n
        self.token_times = [[] for _ in range(users)]
        self.user = [dict(layer=0, wait=0, start=0.0) for _ in range(users)]

    def push(self, t, kind, *args):
        heapq.heappush(self.events, (t, next(self.seq), kind, args))

    def holders(self, expert):
        n, r = self.p['owners'], expert % self.p['owners']
        return [r, (r + 1) % n] if self.p['replicas'] else [r]

    def assign(self, experts):
        """The owner each expert is asked from: of the holders, the one with fewer of this layer's experts so far (the balanced assignment)."""
        load, out = {}, {}
        for e in experts:
            o = min(self.holders(e), key=lambda x: (load.get(x, 0), self.rng.random()))
            load[o] = load.get(o, 0) + 1
            out[e] = o
        return out

    def run(self, tokens_per_user):
        for u in range(self.users):
            self.user[u]['start'] = self.rng.random() * 3.0
            self.push(self.user[u]['start'], 'go', u, 'qkv')
        done = 0
        while self.events and done < self.users * tokens_per_user:
            t, _, kind, args = heapq.heappop(self.events)
            self.now = t
            if kind == 'go':
                self.go(*args)
            elif kind == 'arrive':
                o, call = args
                self.queue[o].append(call)
                self.serve(o)
            elif kind == 'done':
                o, group = args
                self.busy[o] = False
                for c in group:
                    c['req']['left'] -= 1
                    if c['req']['left'] == 0:
                        self.push(self.now + self.p['rtt'] / 2, 'reply', c['req']['user'], c['req']['stage'])
                self.serve(o)
            elif kind == 'reply':
                u, stage = args
                s = self.user[u]
                s['wait'] -= 1
                if s['wait'] == 0:
                    if stage == 'qkv':
                        self.push(self.now + self.p['local_after_qkv'], 'go', u, 'experts')
                    elif stage == 'experts':
                        s['layer'] += 1
                        nxt = 'qkv' if s['layer'] < self.p['layers'] else 'head'
                        self.push(self.now + self.p['local_after_experts'], 'go', u, nxt)
                    else:
                        self.token_times[u].append(self.now - s['start'])
                        done += 1
                        s['layer'], s['start'] = 0, self.now
                        self.push(self.now, 'go', u, 'qkv')
        return self

    def request(self, u, stage, owner, calls):
        """One request to `owner` with several calls; it replies when all of them are served."""
        req = dict(user=u, stage=stage, left=len(calls))
        for i, c in enumerate(calls):
            c = dict(c, req=req, overhead=self.p['request_overhead'] if i == 0 else 0.0)
            self.push(self.now + self.p['rtt'] / 2, 'arrive', owner, c)

    def go(self, u, stage):
        p, s = self.p, self.user[u]
        if stage == 'qkv':
            owners = list(range(p['qkv_owners']))
            if not owners:
                self.push(self.now + p['local_after_qkv'], 'go', u, 'experts')
                return
            s['wait'] = len(owners)
            for o in owners:
                self.request(u, 'qkv', o, [dict(kind='qkv', cost=p['qkv_service'], expert=None)])
        elif stage == 'experts':
            picked = choose(self.rng, self.weights, p['top'])
            plan = self.assign([s['layer'] * p['experts_per_layer'] + e for e in picked])
            by_owner = {}
            for e, o in plan.items():
                by_owner.setdefault(o, []).append(e)
            s['wait'] = len(by_owner)
            for o, es in by_owner.items():
                self.request(u, 'experts', o, [dict(kind='expert', cost=p['expert_service'], expert=e) for e in es])
        else:
            s['wait'] = p['owners']
            for o in range(p['owners']):
                self.request(u, 'head', o, [dict(kind='head', cost=p['head_service'], expert=None)])

    def serve(self, o):
        if self.busy[o] or not self.queue[o]:
            return
        first = self.queue[o].pop(0)
        group = [first]
        cost = first['cost'] + first['overhead']
        if first['kind'] == 'expert' and self.policy in ('group', 'ideal'):
            same = [c for c in self.queue[o] if c['kind'] == 'expert' and c['expert'] == first['expert']]
            for c in same:
                self.queue[o].remove(c)
            group += same
            cost = cost_of_tokens(self.policy, first['cost'], len(group)) + sum(c['overhead'] for c in group)
        cost *= 1 + self.p.get('gamma', 0.0) * min(len(self.queue[o]), 4)
        cv = self.p.get('cv', 0.0)
        if cv > 0:
            # The time a pass takes varies from one pass to the next (cache, the helper threads, the other connections): a gamma factor of mean one.
            cost *= self.rng.gammavariate(1 / cv**2, cv**2)
        self.busy[o] = True
        self.busy_time[o] += cost
        self.push(self.now + cost, 'done', o, group)


def tps_per_user(p, users, policy, tokens=24, seeds=(1, 2)):
    out, busy = [], []
    for seed in seeds:
        sim = Sim(p, users, policy, seed).run(tokens)
        times = [t for u in range(users) for t in sim.token_times[u][6:]]
        out.append(1000.0 / st.mean(times))
        busy.append(max(sim.busy_time) / sim.now if sim.now else 0)
    return st.mean(out), st.mean(busy)


# Four nodes as in PERF-108: no replicas, the attention rows on the session peer (no ask), a quarter of the experts on each owner.
def four_nodes(rtt, overhead, local, alpha, cv, expert_service=0.31):
    return dict(owners=4, replicas=False, layers=16, experts_per_layer=64, top=8, alpha=alpha, qkv_owners=0, qkv_service=0.0, cv=cv,
                expert_service=expert_service, head_service=0.35, request_overhead=overhead, rtt=rtt, local_after_qkv=0.0, local_after_experts=local)


# Sixteen nodes as in PERF-134: every expert on two owners, the attention rows from eight owners.
def sixteen_nodes(rtt, overhead, local_a, local_b, alpha, cv, expert_service=0.31):
    return dict(owners=16, replicas=True, layers=16, experts_per_layer=64, top=8, alpha=alpha, qkv_owners=8, qkv_service=0.074, cv=cv,
                expert_service=expert_service, head_service=0.07, request_overhead=overhead, rtt=rtt, local_after_qkv=local_a, local_after_experts=local_b)


def solve_local(make, target, tokens=14):
    """The local work per layer that makes one user run at `target` tokens per second (bisection; the model is monotone in it)."""
    lo, hi = 0.0, 6.0
    for _ in range(10):
        mid = (lo + hi) / 2
        one, _b = tps_per_user(make(mid), 1, 'fifo', tokens=tokens, seeds=(1,))
        if one > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out')
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    alpha, got = fit_alpha()
    report = dict(alpha=alpha, distinct_fitted=got, distinct_measured=DISTINCT_MEASURED)
    print('routing exponent %.1f; distinct experts for 2, 4, 8 tokens: model %s, measured %s' % (alpha, got, DISTINCT_MEASURED))
    # PERF-108 also measured that the part of a token on the user's own node grows by 2.3 ms for each extra user (shared cores of the node, or the owner of
    # that node answering later): 0.144 ms a layer. It is measured, so the four-node model carries it.
    extra = 2.3 / 16
    best = None
    rtts, overs, cvs, gammas = ((0.08, 0.15), (0.03,), (0.0, 0.5), (0.0, 0.2, 0.4)) if args.quick else ((0.08, 0.15), (0.02, 0.06), (0.0, 0.5), (0.0, 0.1, 0.2, 0.4))
    for rtt in rtts:
        for overhead in overs:
            for cv in cvs:
                for gamma in gammas:
                    mk = lambda m: dict(four_nodes(rtt, overhead, m, alpha, cv), gamma=gamma)
                    loc = solve_local(mk, TPS_MEASURED_4[1])
                    curve = {}
                    for u in (1, 2, 3, 4):
                        p = dict(four_nodes(rtt, overhead, loc + extra * (u - 1), alpha, cv), gamma=gamma)
                        curve[u] = tps_per_user(p, u, 'fifo', tokens=18, seeds=(1, 2))[0]
                    err = sum(((curve[u] / curve[1]) - (TPS_MEASURED_4[u] / TPS_MEASURED_4[1])) ** 2 for u in (2, 3, 4))
                    if best is None or err < best[0]:
                        best = (err, rtt, overhead, cv, gamma, loc, curve)
    err, rtt, overhead, cv, gamma, loc, curve = best
    print('four nodes, best fit: rtt %.2f ms, overhead %.2f ms, variation cv %.1f, contention gamma %.1f, local work %.3f ms a layer (+%.3f for each extra user)' % (rtt, overhead, cv, gamma, loc, extra))
    print('  users:        ', [1, 2, 3, 4])
    print('  measured r(U):', [round(TPS_MEASURED_4[u] / TPS_MEASURED_4[1], 2) for u in (1, 2, 3, 4)])
    print('  model r(U):   ', [round(curve[u] / curve[1], 2) for u in (1, 2, 3, 4)])
    report['four_nodes'] = dict(rtt=rtt, overhead=overhead, cv=cv, gamma=gamma, local_per_layer=loc, extra_local_per_user=extra,
                                measured={u: round(TPS_MEASURED_4[u] / TPS_MEASURED_4[1], 3) for u in curve}, model={u: round(curve[u] / curve[1], 3) for u in curve})
    # Sixteen nodes (PERF-134, glibc: 47.7 tokens per second for one user). The round trip of an ask is the 0.11 ms that PERF-130 left after the owner's own work.
    target, rtt16 = 47.7, 0.11
    report['sixteen_nodes'] = dict(target_tokens_per_second=target, rtt=rtt16, overhead=overhead, cv=cv, gamma=gamma, scenarios={})
    for label, with_extra in (('node part constant', False), ('node part grows 0.144 ms a layer for each extra user', True)):
        mk16 = lambda m: dict(sixteen_nodes(rtt16, overhead, m / 2, m / 2, alpha, cv), gamma=gamma)
        local16 = solve_local(mk16, target)
        one, _b = tps_per_user(mk16(local16), 1, 'fifo', tokens=14, seeds=(1,))
        print('sixteen nodes, %s: local work %.3f ms a layer; one user %.1f tokens per second (target %.1f)' % (label, local16, one, target))
        rows = {}
        for policy in ('fifo', 'group', 'ideal'):
            row, base = {}, None
            for u in (1, 2, 4, 6, 8):
                bump = extra * (u - 1) if with_extra else 0.0
                p = dict(sixteen_nodes(rtt16, overhead, local16 / 2, local16 / 2 + bump, alpha, cv), gamma=gamma)
                tps, busy = tps_per_user(p, u, policy, tokens=18, seeds=(1, 2))
                base = base or tps
                row[u] = dict(tokens_per_second=round(tps, 1), vs_one_user=round(tps / base, 3), busiest_owner=round(busy, 2))
            rows[policy] = row
            print('  %-5s ' % policy + '  '.join('%d users: %.1f (%.2f)' % (u, r['tokens_per_second'], r['vs_one_user']) for u, r in row.items()))
        report['sixteen_nodes']['scenarios'][label] = dict(local_per_layer=local16, one_user_tokens_per_second=round(one, 1), policies=rows)
    # Fewer bytes per token (weights of about 3.5 bits instead of 16, 4.6 times fewer): what an owner takes to stream a call shrinks by the factor `scale`, the
    # rest of the step (the round trips, the local work) does not. 1.0 is BF16 as now; 0.22 is the ideal case in which the kernel keeps up with the memory;
    # 0.5 is a kernel that decodes the low-bit weights at half the speed of the memory. The local work is left as it is, which understates the gain on the
    # session peer's own matrices.
    print('fewer bytes per token (owners only, local work unchanged):')
    quant = {}
    for scale in (1.0, 0.5, 0.22):
        row, base = {}, None
        for u in (1, 2, 4, 8):
            p = dict(sixteen_nodes(rtt16, overhead, local16 / 2, local16 / 2, alpha, cv, expert_service=0.31 * scale), gamma=gamma)
            p['qkv_service'] *= scale
            p['head_service'] *= scale
            tps, busy = tps_per_user(p, u, 'fifo', tokens=18, seeds=(1, 2))
            base = base or tps
            row[u] = dict(tokens_per_second=round(tps, 1), vs_one_user=round(tps / base, 3), busiest_owner=round(busy, 2))
        quant[scale] = row
        print('  service x%.2f ' % scale + '  '.join('%d users: %.1f (%.2f, busiest owner %.0f%%)' % (u, r['tokens_per_second'], r['vs_one_user'], 100 * r['busiest_owner']) for u, r in row.items()))
    report['sixteen_nodes']['fewer_bytes_per_token'] = quant
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(report, f, indent=1)


if __name__ == '__main__':
    main()
