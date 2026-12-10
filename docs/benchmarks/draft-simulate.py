"""Token drafters on real greedy continuations, in tokens a second of the stack of ADR 0101 (PERF-185).
For every prompt the model's greedy continuation is known (generate_drafts.py). A speculative pass at position t sends the last token and k drafted tokens (k + 1 rows); the model confirms the longest prefix of the drafts
that equals its own continuation and adds one token of its own, so the pass advances by accepted + 1 tokens and costs the time of a pass of k + 1 rows on the stack (hybrid-70-budget.py: stacked_pass_ms).
Drafters (all exact: a wrong draft only costs rows): `repo_today` (RepetitionDrafter, n = 4 down to 1, the latest occurrence, always 5 drafts when anything matches), `repo_long` (the same drafter with n up to 32 and 7 drafts), `longest_best`
(the earlier occurrence with the longest match, 7 drafts), `rule_k` (longest_best, the number of drafts set by the match length), `cost_aware` (longest_best, the number of drafts that maximizes the expected tokens a millisecond,
from the acceptance of the OTHER prompts: leave-one-out), `oracle_k` (longest_best with exactly the number of drafts that will be confirmed: the ceiling of any rule for the number of drafts).
Usage: python -I simulate_drafters.py DRAFTS_JSON BUDGET_PY
"""
import contextlib
import io
import json
import sys
from collections import defaultdict

drafts_json, budget_py = sys.argv[1], sys.argv[2]
ns = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(open(budget_py, encoding="utf-8").read(), "budget", "exec"), ns)
STACKS = {
    "exact stack": dict(path=ns["PATH_LEAN"], overlap=True, wire2=False, aes128=True),
    "with 2-byte wire": dict(path=ns["PATH_LEAN"], overlap=True, wire2=True, aes128=True),
    # PERF-186: UDP datagrams on the loopback (measured; the reliability layer and the authenticated encryption are assumed) and the experts' kernel brought to the projection kernel's rate (assumed)
    "UDP path": dict(path=ns["PATH_UDP"], overlap=True, wire2=False, aes128=True, tls=ns["TLS_UDP"]),
    "UDP path + faster experts": dict(path=ns["PATH_UDP"], overlap=True, wire2=False, aes128=True, tls=ns["TLS_UDP"], owner_scale=ns["OWNER_FASTER"]),
    "UDP path + measured expert kernel": dict(path=ns["PATH_UDP"], overlap=True, wire2=False, aes128=True, tls=ns["TLS_UDP"], owner_scale=ns["OWNER_MEASURED"]),
    "UDP + faster experts + 2-byte wire": dict(path=ns["PATH_UDP"], overlap=True, wire2=True, aes128=True, tls=ns["TLS_UDP"], owner_scale=ns["OWNER_FASTER"]),
}
MAX_DRAFT = 7  # 8 rows at most, as in the stack (in the UDP stacks a row is cheap and more rows could pay: not explored)
PASS_MS = {name: [None] + [ns["stacked_pass_ms"](r, **kw) for r in range(1, MAX_DRAFT + 2)] for name, kw in STACKS.items()}
BUCKETS = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 8), (9, 16), (17, 10**9)]


def bucket(n):
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= n <= hi:
            return i
    return 0


def match_length(ctx, start, n_max):
    """Length of the common suffix of ctx[:start + L] ... i.e. how many tokens before position `start` equal the tokens before the end of ctx, up to n_max."""
    n = 0
    end = len(ctx)
    while n < n_max and start - 1 - n >= 0 and ctx[start - 1 - n] == ctx[end - 1 - n]:
        n += 1
    return n


def propose_repo(ctx, k, shortest=1, longest=4):
    """The repository's RepetitionDrafter: n from longest down to shortest, the latest earlier occurrence, `k` drafts."""
    length = len(ctx)
    for n in range(min(longest, length - 1), shortest - 1, -1):
        suffix = ctx[length - n :]
        for start in range(length - n - 1, -1, -1):
            if ctx[start : start + n] == suffix:
                frm = start + n
                to = min(frm + k, length)
                if frm < to:
                    return ctx[frm:to], n
    return [], 0


def propose_longest(ctx, k, best=True, n_max=64):
    """The earlier position whose preceding tokens match the context's end the longest (the latest of the ties); `k` drafts that followed it."""
    length = len(ctx)
    found, found_n = None, 0
    for start in range(length - 1, 0, -1):  # `start` is where the draft would begin
        n = match_length(ctx, start, n_max)
        if n > found_n:
            found, found_n = start, n
            if not best:
                break
    if found is None or found_n == 0:
        return [], 0
    return ctx[found : found + k], found_n


def rule_k(n):
    return 7 if n >= 8 else 5 if n >= 5 else 3 if n >= 3 else 2 if n >= 2 else 0


def run(record, policy, table=None):
    """Passes over the continuation: returns (tokens, passes, rows, drafted, accepted, [rows of each pass])."""
    prompt, gen = record["prompt"], record["gen"]
    t = 0
    passes, rows_list, drafted, accepted = 0, [], 0, 0
    while t < len(gen):
        ctx = prompt + gen[:t]
        d, n = policy(ctx, gen, t, table)
        d = d[: min(MAX_DRAFT, len(gen) - t - 1)] if len(gen) - t - 1 >= 0 else []
        acc = 0
        while acc < len(d) and d[acc] == gen[t + acc]:
            acc += 1
        passes += 1
        rows_list.append(1 + len(d))
        drafted += len(d)
        accepted += acc
        t += acc + 1
    return len(gen), passes, sum(rows_list), drafted, accepted, rows_list


def pol_none(ctx, gen, t, table):
    return [], 0


def pol_repo(ctx, gen, t, table):
    return propose_repo(ctx, 5)


def pol_repo_long(ctx, gen, t, table):
    return propose_repo(ctx, 7, shortest=1, longest=32)


def pol_longest_best(ctx, gen, t, table):
    return propose_longest(ctx, 7, best=True)


def pol_rule(ctx, gen, t, table):
    d, n = propose_longest(ctx, 7, best=True)
    return d[: rule_k(n)], n


def pol_oracle(ctx, gen, t, table):
    d, n = propose_longest(ctx, 7, best=True)
    acc = 0
    while acc < len(d) and t + acc < len(gen) and d[acc] == gen[t + acc]:
        acc += 1
    return d[:acc], n


def make_cost_aware(stack):
    def pol(ctx, gen, t, table):
        d, n = propose_longest(ctx, 7, best=True)
        if not d:
            return [], 0
        q = table[bucket(n)]
        best_k, best_rate, expect, prod = 0, 1.0 / PASS_MS[stack][1], 0.0, 1.0
        for k in range(1, len(d) + 1):
            prod *= q[k]
            expect += prod
            rate = (1.0 + expect) / PASS_MS[stack][1 + k]
            if rate > best_rate:
                best_k, best_rate = k, rate
        return d[:best_k], n
    return pol


def learn_table(records):
    """q[bucket][j] = P(draft j is right | the drafts before it were), from longest_best with 7 drafts, smoothed with a prior of 2 trials at 0.5."""
    trials, wins = defaultdict(float), defaultdict(float)
    for rec in records:
        prompt, gen = rec["prompt"], rec["gen"]
        for t in range(len(gen)):
            d, n = propose_longest(prompt + gen[:t], 7, best=True)
            for j, tokn in enumerate(d):
                if t + j >= len(gen):
                    break
                b = bucket(n)
                trials[(b, j + 1)] += 1
                if tokn == gen[t + j]:
                    wins[(b, j + 1)] += 1
                else:
                    break
    return [[None] + [(wins[(b, j)] + 1.0) / (trials[(b, j)] + 2.0) for j in range(1, MAX_DRAFT + 1)] for b in range(len(BUCKETS))]


def main():
    records = json.load(open(drafts_json, encoding="utf-8"))
    kinds = sorted({r["kind"] for r in records})
    print("prompts:", ", ".join("%s (%s)" % (r["name"], r["kind"]) for r in records))
    policies = [("no draft", pol_none), ("repo_today (n<=4, 5 drafts)", pol_repo), ("repo_long (n<=32, 7 drafts)", pol_repo_long), ("longest_best (7 drafts)", pol_longest_best), ("rule_k (by match length)", pol_rule), ("cost_aware (leave-one-out)", None), ("oracle_k (ceiling)", pol_oracle)]
    for stack in STACKS:
        print("\n=== %s: tokens a second (the draft is free; PC software only, no wire) by text kind, then overall ===" % stack)
        print("%-30s %s  %8s | %6s %6s %7s" % ("drafter", " ".join("%8s" % k for k in kinds), "overall", "tok/pass", "rows", "p-hat"))
        for name, pol in policies:
            per_kind = defaultdict(lambda: [0, 0.0])
            tot = [0, 0, 0, 0, 0, 0.0]
            for i, rec in enumerate(records):
                policy, table = pol, None
                if name.startswith("cost_aware"):
                    table = learn_table([r for j, r in enumerate(records) if j != i])
                    policy = make_cost_aware(stack)
                tokens, passes, rows, drafted, accepted, rows_list = run(rec, policy, table)
                ms = sum(PASS_MS[stack][r] for r in rows_list)
                per_kind[rec["kind"]][0] += tokens
                per_kind[rec["kind"]][1] += ms
                tot[0] += tokens
                tot[1] += passes
                tot[2] += rows
                tot[3] += drafted
                tot[4] += accepted
                tot[5] += ms
            cells = " ".join("%8.1f" % (per_kind[k][0] / per_kind[k][1] * 1000.0) for k in kinds)
            print("%-30s %s  %8.1f | %6.2f %6.2f %7.3f" % (name, cells, tot[0] / tot[5] * 1000.0, tot[0] / tot[1], tot[2] / tot[1], (tot[4] / tot[3]) if tot[3] else 0.0))


main()
