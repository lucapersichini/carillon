"""Tokens copied from the context as extra drafts ON TOP of the model's draft head (neither built). Offline: the model's
tokenizer, this repository's history as what a coding agent writes (whole-file rewrites, edit tool calls, new files,
commit messages). The draft head is NOT run: its draft j is right with a probability taken from PERF-282 (tokens a
verification 1.88, 2.55, 3.09 with 1 to 3 drafts), either the same everywhere or higher where the text is a copy.
Round times are the ring model's passes and PERF-335's drafted rounds (1 Gbit/s, short context). A SIMULATION.

python copydraft.py TOKENIZER.json REPO
"""
import random, subprocess, sys
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
REPO = sys.argv[2]
ids = lambda text: tok.encode(text, add_special_tokens=False).ids

def git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout

def collect():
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

# ms of a pass of the layers by rows (ring model, a row a part), and what a round adds to it
ROWS = [(1, 22.1), (2, 26.0), (3, 31.0), (4, 36.0), (6, 50.0), (8, 65.0), (12, 97.0), (16, 128.0)]
def layers(r):
    for (a, x), (b, y) in zip(ROWS, ROWS[1:]):
        if r <= b:
            return x + (y - x) * (r - a) / (b - a)
    return ROWS[-1][1] + 7.7 * (r - ROWS[-1][0])
MTP_ROUND = {0: 22.8, 1: 35.0, 2: 41.6, 3: 45.9}      # PERF-335, the fast scenario
ADJ = [1.0, 0.76 / 0.88, 0.81 / 0.88]

NMAX = 8

def index_of(text):
    """for every run of 1 to NMAX tokens, the last two places it ended"""
    places = [dict() for _ in range(NMAX + 1)]
    for end in range(1, len(text) + 1):
        for n in range(1, min(NMAX, end) + 1):
            k = tuple(text[end - n:end])
            old = places[n].get(k)
            places[n][k] = (end, old[0] if old else None)
    return places

class Lookup:
    def __init__(self, text, base):
        self.text = list(text)
        self.base = base
        self.own = [dict() for _ in range(NMAX + 1)]
    def add(self, t):
        self.text.append(t)
        end = len(self.text)
        for n in range(1, min(NMAX, end) + 1):
            k = tuple(self.text[end - n:end])
            old = self.own[n].get(k) or self.base[n].get(k)
            self.own[n][k] = (end, old[0] if old else None)
    def find(self, follow=None):
        """(length of the match, where it continues): the place followed from the round before if it still matches, else the latest longest"""
        t = self.text
        L = len(t)
        if follow is not None and 1 <= follow < L and t[follow - 1] == t[-1]:
            n = 1
            while n < NMAX and follow - 1 - n >= 0 and t[follow - 1 - n] == t[-1 - n]:
                n += 1
            if n >= 2:
                return n, follow
        for n in range(min(NMAX, L), 0, -1):
            k = tuple(t[-n:])
            p = self.own[n].get(k) or self.base[n].get(k)
            if p:
                for at in p:
                    if at is not None and at < L:
                        return n, at
        return 0, None

def predictable(context, base, written):
    """for each written token: whether a lookup with 3 or more matching tokens would have said it"""
    lk, out = Lookup(context, base), []
    for w in written:
        n, at = lk.find()
        out.append(n >= 3 and lk.text[at] == w)
        lk.add(w)
    return out

def simulate(context, base, written, policy, qs, rnd, catch_up=0.6, long_scale=1.0):
    lk = Lookup(context, base)
    done, ms, rows_used, follow, depth = 0, 0.0, 0, None, 0
    N = len(written)
    def mtp(k_from, k_to, alive):
        out = []
        for j in range(k_from, k_to):
            i = done + j
            ok = alive and i < N - 1 and rnd.random() < qs[i] * ADJ[j]
            alive = alive and ok
            out.append(ok)
        return out, alive
    while done < N:
        # written[done] comes out of this round whatever happens; drafts are for written[done + 1 ...]; the token being read is lk.text[-1]
        n, at = lk.find(follow)
        cand = lk.text[at:at + 16] if at is not None else []
        def right_of(d):
            r = 0
            while r < d and r < len(cand) and done + r < N - 1 and cand[r] == written[done + r]:
                r += 1
            return r
        mode, d, head_cost = "mtp", 3, 0.0
        if policy == "copy when 6 tokens match (7 copied)" and n >= 6:
            mode, d = "copy", 7
        elif policy == "copy when 4 match, 3 to 15 as it pays" and (n >= 4 or (depth and n >= 2)):
            mode, d = "copy", depth or 3
        elif policy == "the head's first draft agrees with the copy, then 3 to 15 copied" and n >= 2:
            ok, _ = mtp(0, 1, True)
            if ok[0] and right_of(1) == 1:
                mode, d, head_cost = "copy", depth or 3, 3.0
        elif policy == "oracle: copy exactly as far as it is right":
            r = right_of(15)
            if r >= 3:
                mode, d = "copy", r
        if mode == "copy":
            d = max(1, min(d, len(cand), N - done - 1))
            if len(cand) == 0 or d <= 0:
                mode = "mtp"
        if mode == "copy":
            r = right_of(d)
            got = 1 + r
            cost = layers(1 + d) * (long_scale if 1 + d > 4 else 1.0) + 0.39 * (1 + d) + 0.35 + catch_up * got + head_cost
            depth = min(15, 2 * d + 1) if r == d else (0 if r < 2 else 3)
            follow = at + r if r == d else None
        else:
            k = min(3, N - done - 1)
            ok, _ = mtp(0, k, True)
            r = 0
            while r < k and ok[r]:
                r += 1
            got = 1 + r
            cost = MTP_ROUND[k]
            follow = None
            depth = 0
        for t in written[done:done + got]:
            lk.add(t)
        done += got
        ms += cost
    return done, ms

works = collect()
POL = ["draft head alone (3 drafts)", "copy when 6 tokens match (7 copied)", "copy when 4 match, 3 to 15 as it pays", "the head's first draft agrees with the copy, then 3 to 15 copied", "oracle: copy exactly as far as it is right"]
for kind, items in works.items():
    bases = [index_of(c) for c, _ in items]
    pred = [predictable(c, b, w) for (c, w), b in zip(items, bases)]
    share = sum(map(sum, pred)) / sum(map(len, pred))
    print("\n== %s: %d texts, %d tokens written; a 3-token lookup says the next token for %.0f%% of them" % (kind, len(items), sum(len(w) for _, w in items), 100 * share))
    for scen, label in ((None, "head equally right everywhere (0.88)"), (0.97, "head 0.97 where the text is a copy, less elsewhere (0.88 on average)")):
        print("  -- " + label, flush=True)
        for variant, kw in (("", {}), (" [head catch-up 2.2 ms a row]", dict(catch_up=2.2)), (" [long rounds 25% cheaper]", dict(long_scale=0.75))):
            base = None
            for pol in POL:
                if variant and pol == POL[0]:
                    pass
                tokens = ms = 0.0
                rnd = random.Random(7)
                for (c, w), pr, b in zip(items, pred, bases):
                    if scen is None:
                        qs = [0.88] * len(w)
                    else:
                        lo = max(0.5, (0.88 - share * scen) / max(1e-9, 1 - share))
                        qs = [scen if p else lo for p in pr]
                    t, m = simulate(c, b, w, pol, qs, rnd, **kw)
                    tokens, ms = tokens + t, ms + m
                rate = 1000 * tokens / ms
                base = base or rate
                print("     %-68s %5.1f tok/s  x%.2f%s" % (pol, rate, rate / base, variant), flush=True)
