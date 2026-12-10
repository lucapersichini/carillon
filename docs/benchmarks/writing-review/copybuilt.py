"""The copy drafts AS BUILT (PERF-343, `set_copy_drafts`, the rule of `copied_from` in the ring node), on the proxy texts of copydraft.py: the model's tokenizer, this repository's history as what a coding agent writes.
How many drafts the rule copies and how many of them are the text (a property of the texts), and what that would be in tokens a second under round costs given as a table. The draft head is NOT run (its draft j is
right with a probability from PERF-282) and no model weights are used: the real model writes other texts. A SIMULATION.

python copybuilt.py TOKENIZER.json REPO [COSTS.json]
COSTS.json (optional): {"copy_ms": {"rows": ms a round of that many rows of copied drafts takes on one node here (qwen36-node-read --long)}, "catch_up_ms": the head reading one copied row later}; its rounds are
taken to the ring by their ratio to the round of 4 rows, the head's catching up too. A round of the head here always drafts 3, with no gate and no rest. Without it the ring model of copydraft.py."""
import json, random, subprocess, sys
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
REPO = sys.argv[2]
COSTS = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
ids = lambda text: tok.encode(text, add_special_tokens=False).ids
# the program's constants
MOST_DRAFTS, MOST_COPIED, COPY_LOOK_BACK = 3, 15, 64


def git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout


def collect():
    """the texts of copydraft.py"""
    works = {"whole file rewritten": [], "edit tool call": [], "new file": [], "commit message": []}
    for rev in git("log", "--format=%H", "-n", "250").split():
        mod = [f for f in git("diff", "--name-only", "--diff-filter=M", rev + "~1", rev).splitlines() if f.endswith((".rs", ".py"))]
        new = [f for f in git("diff", "--name-only", "--diff-filter=A", rev + "~1", rev).splitlines() if f.endswith((".rs", ".py"))]
        for path in mod[:2]:
            old_file, new_file = git("show", f"{rev}~1:{path}"), git("show", f"{rev}:{path}")
            ctx = ids(f"Read {path}:\n{old_file}\n")
            if not 100 < len(ctx) < 30000:
                continue
            if len(works["whole file rewritten"]) < 25 and len(ctx) < 8000:
                works["whole file rewritten"].append((ctx, ids(new_file)[:3000]))
            diff = git("diff", "-U3", rev + "~1", rev, "--", path)
            old, nw, started = [], [], False
            hunks = []
            for line in diff.splitlines():
                if line.startswith("@@"):
                    if old or nw:
                        hunks.append(("\n".join(old), "\n".join(nw)))
                    old, nw, started = [], [], True
                elif started and line[:1] in (" ", "-", "+"):
                    if line[0] in " -":
                        old.append(line[1:])
                    if line[0] in " +":
                        nw.append(line[1:])
            if old or nw:
                hunks.append(("\n".join(old), "\n".join(nw)))
            for a, b in hunks[:3]:
                if len(works["edit tool call"]) < 100:
                    call = f"<tool_call>\n<function=edit>\n<parameter=path>\n{path}\n</parameter>\n<parameter=oldText>\n{a}\n</parameter>\n<parameter=newText>\n{b}\n</parameter>\n</function>\n</tool_call>"
                    works["edit tool call"].append((ctx, ids(call)[:1500]))
        for path in new[:1]:
            if len(works["new file"]) < 20 and mod:
                ctx = ids(git("show", f"{rev}~1:{mod[0]}"))[:8000]
                works["new file"].append((ctx, ids(git("show", f"{rev}:{path}"))[:2000]))
        body = git("log", "-1", "--format=%B", rev).strip()
        if len(body) > 200 and len(works["commit message"]) < 40 and mod:
            works["commit message"].append((ids(git("diff", "-U1", rev + "~1", rev, "--", mod[0])[:20000]), ids(body)[:600]))
    return works


class History:
    """the sequence read, and where each token was read (the program scans the sequence; the places make the same search quick here)"""

    def __init__(self, context):
        self.text, self.places = [], {}
        for t in context:
            self.add(t)

    def add(self, t):
        self.places.setdefault(t, []).append(len(self.text))
        self.text.append(t)

    def copied(self, last, matching, want):
        """`copied_from`: `last` is the token to read, not in the history yet; no stop tokens in these texts"""
        h, n = self.text, len(self.text)
        at = lambda i: h[i] if i < n else last
        best, found = max(matching, 1) - 1, None
        for i in reversed(self.places.get(last, ())):
            end = i + 1
            if end <= best or at(end - 1 - best) != at(n - best):
                continue
            agreed = 1
            while agreed < COPY_LOOK_BACK and agreed < end and at(end - 1 - agreed) == at(n - agreed):
                agreed += 1
            if agreed > best:
                best, found = agreed, end
                if agreed >= COPY_LOOK_BACK:
                    break
        return [] if found is None else h[found:found + want]


# ms of a pass of the layers by rows (ring model of copydraft.py), and what a round adds to it
ROWS = [(1, 22.1), (2, 26.0), (3, 31.0), (4, 36.0), (6, 50.0), (8, 65.0), (12, 97.0), (16, 128.0)]


def table(points, r):
    for (a, x), (b, y) in zip(points, points[1:]):
        if r <= b:
            return x + (y - x) * (r - a) / (b - a)
    return points[-1][1] + (points[-1][1] - points[-2][1]) / (points[-1][0] - points[-2][0]) * (r - points[-1][0])


HEAD_ROUND = {0: 22.8, 1: 35.0, 2: 41.6, 3: 45.9}      # PERF-335 on the ring, the fast scenario
ADJ = [1.0, 0.76 / 0.88, 0.81 / 0.88]
# a round of 4 rows on the ring without its head: the round of 3 drafts of one user (45.5 to 47.0 ms) less the head's 7.7 (PERF-342, qwen36-heads-ring-node0.json)
RING_FOUR_ROWS = 38.0


def copy_cost(rows, catch_up):
    if COSTS is None:
        return table(ROWS, rows) + 0.39 * rows + 0.35
    points = sorted((int(k), v) for k, v in COSTS["copy_ms"].items())
    # one node's rounds here, scaled so that a round of 4 rows costs what it costs on the ring
    return table(points, rows) * RING_FOUR_ROWS / table(points, 4)


def simulate(context, written, rule, qs, rnd, catch_up):
    """`rule`: None (the head alone), or (matching, most). Returns tokens, ms, head rounds, copy rounds, drafts copied, copied drafts taken. written[done] comes out of a round whatever happens; the token the
    round reads is the last one of the history's continuation (written[done - 1], or the context's last)"""
    hist = History(context[:-1])
    last = context[-1]
    done, ms, heads, copies, drafted, taken, owed = 0, 0.0, 0, 0, 0, 0, 0
    N = len(written)
    while done < N:
        most = N - done
        copied = []
        if rule and most >= 2:
            want = min(rule[1], most - 1, MOST_COPIED)
            copied = hist.copied(last, rule[0], want)
            if len(copied) < min(want, MOST_DRAFTS) or not copied:
                copied = []
        if copied:
            # the model says written[done] after `last`; a draft is taken while it is what the model says
            right = 0
            while right < len(copied) and done + right < N and copied[right] == written[done + right]:
                right += 1
            got = min(1 + right, N - done)
            ms += copy_cost(1 + len(copied), catch_up)
            owed += got
            copies, drafted, taken = copies + 1, drafted + len(copied), taken + got - 1
        else:
            k = min(MOST_DRAFTS, most - 1)
            alive, right = True, 0
            for j in range(k):
                alive = alive and rnd.random() < qs[min(done + j, N - 1)] * ADJ[j]
                right += alive
            got = 1 + right
            ms += HEAD_ROUND[k] + catch_up * owed
            owed = 0
            heads += 1
        for t in written[done:done + got]:
            hist.add(last)
            last = t
        done += got
    # what the head still owes it reads before it drafts again
    return done, ms + catch_up * owed, heads, copies, drafted, taken


def predictable(context, written):
    """for each written token: whether the longest earlier place with 3 or more matching tokens would have said it"""
    hist, last, out = History(context[:-1]), context[-1], []
    for w in written:
        c = hist.copied(last, 3, 1)
        out.append(bool(c) and c[0] == w)
        hist.add(last)
        last = w
    return out


RULES = [None, (6, 7), (6, 15), (4, 7), (3, 15), (8, 15), (6, 3)]
works = collect()
catch_ups = [0.6, 2.2] if COSTS is None else [COSTS["catch_up_ms"] * RING_FOUR_ROWS / COSTS["copy_ms"]["4"]]
for kind, items in works.items():
    pred = [predictable(c, w) for c, w in items]
    share = sum(map(sum, pred)) / sum(map(len, pred))
    print("\n== %s: %d texts, %d tokens written; copying with 3 matching tokens says the next token for %.0f%% of them" % (kind, len(items), sum(len(w) for _, w in items), 100 * share), flush=True)
    for scen, label in ((None, "head equally right everywhere (0.88)"), (0.97, "head 0.97 where the text is a copy, less elsewhere, never under 0.5 (0.88 on average unless most of the text is a copy)")):
        for catch_up in catch_ups:
            print("  -- %s; the head's catching up %.2f ms a copied row" % (label, catch_up))
            base = None
            for rule in RULES:
                tokens = ms = heads = copies = drafted = taken = 0
                rnd = random.Random(7)
                for (c, w), pr in zip(items, pred):
                    if scen is None:
                        qs = [0.88] * len(w)
                    else:
                        lo = max(0.5, (0.88 - share * scen) / max(1e-9, 1 - share))
                        qs = [scen if p else lo for p in pr]
                    t, m, h, cp, d, tk = simulate(c, w, rule, qs, rnd, catch_up)
                    tokens, ms, heads, copies, drafted, taken = tokens + t, ms + m, heads + h, copies + cp, drafted + d, taken + tk
                rate = 1000 * tokens / ms
                base = base or rate
                name = "the head alone" if rule is None else "copy where %d match, to %d" % rule
                more = "" if not copies else "; rounds that copy %2.0f%%, drafts a round %4.1f, taken %4.1f (%2.0f%%), tokens from copy rounds %2.0f%%" % (
                    100 * copies / (copies + heads), drafted / copies, taken / copies, 100 * taken / drafted, 100 * (taken + copies) / tokens)
                print("     %-30s %5.1f tok/s x%.2f%s" % (name, rate, rate / base, more), flush=True)
