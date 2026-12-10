"""How predictable is what a coding agent writes? Offline: the real tokenizer, this repository's history as the work.

For a commit and a changed file the agent is taken to have read the file as it was; what it then writes is (a) the edit as a
tool call (old text and new text), (b) the whole new file, or (c) the commit message (prose). Guesses come from the text
itself (the last place the last tokens were); a round reads the last token and d guessed ones and gives one token more
than the leading guesses that were right. Nothing is run on a ring: round costs are taken from the 1 Gbit/s run.

python docs/benchmarks/qwen36-draft-agent-sim.py TOKENIZER.json   (from the repository root; needs `tokenizers`)
"""
import subprocess
import sys

from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
ids = lambda text: tok.encode(text, add_special_tokens=False).ids


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout


def hunks(old_rev, new_rev, path):
    out, old, new = [], [], []
    for line in git("diff", "-U3", old_rev, new_rev, "--", path).splitlines():
        if line.startswith("@@"):
            if old or new:
                out.append(("\n".join(old), "\n".join(new)))
            old, new = [], []
            started = True
        elif old is not None and line[:1] in (" ", "-", "+") and not line.startswith(("---", "+++")):
            if line[0] in " -":
                old.append(line[1:])
            if line[0] in " +":
                new.append(line[1:])
    if old or new:
        out.append(("\n".join(old), "\n".join(new)))
    return out


def collect(most_commits=60):
    works = {"edit": [], "whole file": [], "prose": []}
    log = git("log", "--format=%H", "-n", "400").split()
    used = 0
    for rev in log:
        files = [f for f in git("diff", "--name-only", "--diff-filter=M", rev + "~1", rev).splitlines() if f.endswith((".rs", ".py"))]
        if not files:
            continue
        for path in files[:2]:
            old_file = git("show", f"{rev}~1:{path}")
            new_file = git("show", f"{rev}:{path}")
            context = ids(f"Read {path}:\n{old_file}\n")
            if len(context) > 30000 or len(context) < 100:
                continue
            for old, new in hunks(rev + "~1", rev, path)[:4]:
                call = f"<tool_call>\n<function=edit>\n<parameter=path>\n{path}\n</parameter>\n<parameter=oldText>\n{old}\n</parameter>\n<parameter=newText>\n{new}\n</parameter>\n</function>\n</tool_call>"
                works["edit"].append((context, ids(call)[:1500]))
            if len(works["whole file"]) < 25 and len(context) < 8000:
                works["whole file"].append((context, ids(new_file)[:3000]))
        body = git("log", "-1", "--format=%B", rev).strip()
        if len(body) > 200:
            works["prose"].append((ids(git("diff", "-U1", rev + "~1", rev, "--", files[0])[:20000]), ids(body)[:600]))
        used += 1
        if used >= most_commits:
            break
    return works


def run(context, written, policy, first, extra, index_most=8):
    """Tokens written and milliseconds, rounds of `policy(match)` guesses."""
    text = list(context)
    # the places every run of n tokens ended last
    places = [dict() for _ in range(index_most + 1)]

    def learn(end):
        for n in range(1, index_most + 1):
            if end >= n:
                places[n][tuple(text[end - n:end])] = end

    for end in range(1, len(text)):
        learn(end)
    done, ms = 0, 0.0
    while done < len(written):
        match, at = 0, None
        for n in range(index_most, 0, -1):
            if len(text) >= n:
                found = places[n].get(tuple(text[-n:]))
                if found is not None:
                    match, at = n, found
                    break
        # the next token to write is written[done]; the last token read is text[-1]
        d = policy(match)
        draft = text[at:at + d] if at is not None else []
        d = min(len(draft), len(written) - done - 1)
        draft = draft[:d]
        right = 0
        while right < d and draft[right] == written[done + right]:
            right += 1
        got = written[done:done + right + 1]
        for token in got:
            learn(len(text))
            text.append(token)
        done += len(got)
        ms += first + extra * d
    return done, ms


policies = {
    "none": lambda m: 0,
    "1 guess (built)": lambda m: 1 if m else 0,
    "1 guess if 2 tokens match": lambda m: 1 if m >= 2 else 0,
    "1 guess if 3 match": lambda m: 1 if m >= 3 else 0,
    "up to 3": lambda m: 0 if m < 2 else 3 if m >= 3 else 1,
    "up to 7": lambda m: 0 if m < 2 else 1 if m == 2 else 3 if m < 6 else 7,
    "up to 15": lambda m: 0 if m < 2 else 1 if m == 2 else 3 if m < 5 else 7 if m < 8 else 15,
}
works = collect()
for kind, items in works.items():
    total = sum(len(w) for _, w in items)
    print(f"\n{kind}: {len(items)} texts, {total} tokens written")
    for costs, label in (((27.0, 9.5), "extra position 9.5 ms"), ((27.0, 14.0), "extra position 14 ms")):
        line = []
        for name, policy in policies.items():
            tokens = ms = 0.0
            for context, written in items:
                t, m = run(context, written, policy, *costs)
                tokens, ms = tokens + t, ms + m
            line.append(f"{name} {1000 * tokens / ms:.0f}")
        print(f"  tok/s, {label}: " + " | ".join(line))
