"""Would guessing the next token pay for a ring at 1 Gbit/s? (PERF-263, an estimate from recorded text, nothing is run.)

The guess is a prompt lookup: the last N tokens are searched earlier in what has been read and written, and the token that followed them the last time is the guess. For every generated token of the recorded
runs it says whether there was a guess and whether it was right. The time model for guessing one token ahead with the two positions overlapped (as a long prompt's parts are): a round that has a guess costs the
exchanges of two tokens (the exchanges of the two go one after the other and are the longer side), a round without one costs a token as today; the round gives 2 tokens when the guess was right, else 1.

python qwen36-draft-estimate.py PROMPTS.json RESULT.json [RESULT.json ...] [--compute 11.2] [--exchange 15.9]
PROMPTS.json: a list of scenarios with "name" and "prompt" (token ids); RESULT.json: node results of `qwen-ring-node` whose scenarios have the same names (their generated "tokens" are read). The default times
are the ring of 16 at an emulated 1 Gbit/s with a switch (PERF-258), ms a token.
"""

import argparse
import json


def guesses(history, generated, longest, shortest):
    """For each generated token: None (no guess) or whether the guess was right."""
    text, out = list(history), []
    for token in generated:
        guess = None
        for n in range(longest, shortest - 1, -1):
            if len(text) <= n:
                continue
            tail = text[-n:]
            for start in range(len(text) - n - 1, -1, -1):
                if text[start:start + n] == tail:
                    guess = text[start + n]
                    break
            if guess is not None:
                break
        out.append(None if guess is None else guess == token)
        text.append(token)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompts")
    p.add_argument("results", nargs="+")
    p.add_argument("--compute", type=float, default=11.2)
    p.add_argument("--exchange", type=float, default=15.9)
    a = p.parse_args()
    prompts = {s["name"]: s["prompt"] for s in json.load(open(a.prompts, encoding="utf-8"))}
    texts, seen = [], set()
    for path in a.results:
        for s in json.load(open(path, encoding="utf-8"))["scenarios"]:
            key = (s["name"], tuple(s["tokens"]))
            if s["name"] in prompts and key not in seen and not any(t[1] == s["tokens"] for t in texts):
                seen.add(key)
                texts.append((s["name"], s["tokens"], prompts[s["name"]]))
    today, overlapped = a.compute + a.exchange, 2 * max(a.compute, a.exchange)
    print("%d different generated texts; a token today %.1f ms, a round of two positions %.1f ms" % (len(texts), today, overlapped))
    for longest, shortest in ((3, 1), (3, 2), (3, 3), (4, 4)):
        total = with_guess = right = 0
        rows = []
        for name, generated, prompt in texts:
            got = guesses(prompt, generated[:], longest, shortest)
            have = [g for g in got if g is not None]
            total, with_guess, right = total + len(got), with_guess + len(have), right + sum(have)
            rows.append("%s %d%% right of %d%%" % (name, round(100 * sum(have) / max(1, len(have))), round(100 * len(have) / max(1, len(got)))))
        cover, hit = with_guess / total, right / max(1, with_guess)
        per_token = (cover * overlapped + (1 - cover) * today) / (cover * (1 + hit) + (1 - cover))
        print("last %d to %d tokens: a guess at %2.0f%% of %d tokens, right %2.0f%% of them -> %.1f ms a token, %.2f times today's speed (%s)" % (
            shortest, longest, 100 * cover, total, 100 * hit, per_token, today / per_token, "; ".join(rows)))
    print("break-even: right %.0f%% of the guesses" % (100 * (overlapped / today - 1)))


if __name__ == "__main__":
    main()
