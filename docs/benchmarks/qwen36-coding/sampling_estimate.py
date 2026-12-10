"""PERF-364: an estimate, not a measurement. How often a draft equal to the likeliest token would still be taken if the
ring drew its tokens with the model card's settings, from the original model's top-5 log-probabilities at the ring's
own tokens (PERF-363's teacher.json), outside the three loops.

    python -I sampling_estimate.py teacher-2026-12-07/teacher.json

With the ring's draw (`mesh_engine::choice`: the token at a position is a function of the probabilities there, the seed
and the position; a draft is taken when it equals the token drawn) a draft equal to the top token is taken with the
probability q(top) of the top token after temperature, top-k and top-p. With only the top 5 known, q(top) is bounded:
- high: the tokens past the 5th weigh nothing (temperature over the top 5, the nucleus inside them);
- low: the rest of the mass R = 1 - sum(top 5) is spread over tokens no likelier than the 5th, which weigh at most
  R * p5^(1/T - 1) after temperature, and the nucleus cut is left out (it can only raise q(top)).
Greedy takes a right draft 100 times in 100. The positions are the ring's greedy text, so drawn text (which goes other
ways) is not what is averaged; and how often the drafts are right at all is the ring's, not estimated here.
"""
import json
import math
import sys

# where each looping answer's loop begins (written tokens; PERF-363)
LOOP_FROM = {"t35": 4376, "t06": 7634, "t26": 5055}
# the model card's settings (Qwen3.6-35B-A3B, "Best Practices"), without the presence penalty
SETTINGS = [("thinking, general tasks (also generation_config.json; the card adds a presence penalty of 1.5)", 1.0, 0.95),
            ("thinking, precise coding tasks (ring_chat.py --sample model with thinking)", 0.6, 0.95),
            ("no thinking (ring_chat.py --sample model without; the card adds a presence penalty of 1.5)", 0.7, 0.80)]


def bounds(ps, t, top_p):
    w = [p ** (1 / t) for p in ps]
    rest = max(0.0, 1 - sum(ps)) * ps[-1] ** (1 / t - 1)
    low = w[0] / (sum(w) + rest)
    total, cum, kept = sum(w), 0.0, 0.0
    for x in w:
        if cum >= top_p * total:
            break
        cum += x
        kept = cum
    return low, min(1.0, w[0] / kept)


def main(path):
    d = json.load(open(path, encoding="utf-8"))
    tops = []
    for s in d["sequences"]:
        key = next((k for k in LOOP_FROM if k in s["name"]), None)
        end = LOOP_FROM[key] if key else len(s["lp_top5"])
        tops += [[math.exp(x) for x in lps] for lps in s["lp_top5"][:end]]
    print(f"{len(tops)} positions outside the loops, {len(d['sequences'])} answers")
    for label, t, top_p in SETTINGS:
        lows, highs = zip(*(bounds(ps, t, top_p) for ps in tops))
        sure = sum(h >= 0.999999 for h in highs) / len(highs)
        print(f"{label}: temperature {t}, top-p {top_p}, top-k 20: a right draft taken {100 * sum(lows) / len(lows):.1f} to "
              f"{100 * sum(highs) / len(highs):.1f} times in 100; the draw is the top token for sure at {100 * sure:.1f} % of positions")


if __name__ == "__main__":
    main(sys.argv[1])
