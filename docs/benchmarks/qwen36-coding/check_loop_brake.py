"""The interface's loop brake (`apps/ring-chat/loop_brake.py`) over the answers the ring wrote in the coding check.

    python -I docs/benchmarks/qwen36-coding/check_loop_brake.py [OUT.json]

Each answer is told to `LoopWatch` token by token, as the interface tells it while the ring writes: the thought with the
thought's rule (PERF-362, thinking on), the answer after it, or the whole answer without thinking (PERF-361), with the
answer's higher bar. Where would the brake fire, and on which block? For the answers it also says where the thought's
stricter rule would fire, which the interface does not apply to them: whether ordinary code and prose ever look like a
loop. No model runs; the tokens are those recorded (`node0-reduced.json` of each run).
"""

import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "apps" / "ring-chat"))

from loop_brake import ANSWER_LEAST_TOKENS, COPIES, LEAST_TOKENS, LONGEST_BLOCK, LoopWatch  # noqa: E402

RUNS = (("PERF-362", "run-2026-12-07-thinking", True), ("PERF-361", "run-2026-12-07", False))


def periodic_tail(tokens, longest=LONGEST_BLOCK):
    """(where the longest periodic tail starts, its period) with at least three periods, or None."""
    best = None
    for period in range(1, min(longest, len(tokens) // 3) + 1):
        start = len(tokens) - period
        while start > 0 and tokens[start - 1] == tokens[start - 1 + period]:
            start -= 1
        if len(tokens) - start >= 3 * period and (best is None or start < best[0]):
            best = (start, period)
    return best


def watched(tokens, least=LEAST_TOKENS):
    watch, started = LoopWatch(least=least), time.perf_counter()
    for token in tokens:
        if watch.push(token):
            break
    seconds = time.perf_counter() - started
    return watch.found, watch.count, seconds


def main():
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "loop-brake-check.json"
    result = {"schema": "qwen36-loop-brake-check-v2",
              "rule": {"copies": COPIES, "least_tokens": LEAST_TOKENS, "answer_least_tokens": ANSWER_LEAST_TOKENS, "longest_block": LONGEST_BLOCK},
              "runs": []}
    told = spent = 0

    def part_of(name, kind, part, least):
        nonlocal told, spent
        found, count, seconds = watched(part, least)
        told, spent = told + count, spent + seconds
        tail = periodic_tail(part)
        entry = {"name": name, "watched": kind, "tokens": len(part),
                 "fires_after_token": None if found is None else found[1], "block": None if found is None else found[0],
                 "periodic_tail": None if tail is None else {"from": tail[0], "period": tail[1]},
                 "loop_tokens_before_the_brake": None if found is None or tail is None else found[1] - tail[0]}
        if kind == "answer":
            # the thought's stricter rule, which the interface does not apply to an answer
            stricter = watched(part)[0]
            entry["thought_rule_would_fire_after"] = None if stricter is None else stricter[1]
        return entry

    for perf, folder, thinking in RUNS:
        record = json.loads((HERE / folder / "node0-reduced.json").read_text(encoding="utf-8"))
        parts = []
        for scenario in record["scenarios"]:
            tokens, name = scenario["tokens"], scenario["name"]
            if not thinking:
                parts.append(part_of(name, "answer", tokens, ANSWER_LEAST_TOKENS))
            elif scenario.get("thinking_finished"):
                # the thought up to its end, then the answer from the end of thinking on
                parts.append(part_of(name, "thinking", tokens[: scenario["thinking_tokens"]], LEAST_TOKENS))
                parts.append(part_of(name, "answer", tokens[scenario["thinking_tokens"]:], ANSWER_LEAST_TOKENS))
            else:
                parts.append(part_of(name, "thinking", tokens, LEAST_TOKENS))
        fired = [f"{p['name']} ({p['watched']})" for p in parts if p["fires_after_token"] is not None]
        stricter = [p["name"] for p in parts if p.get("thought_rule_would_fire_after") is not None]
        result["runs"].append({"perf": perf, "folder": folder, "thinking": thinking, "answers": len(record["scenarios"]),
                               "thoughts_watched": sum(p["watched"] == "thinking" for p in parts),
                               "answers_watched": sum(p["watched"] == "answer" for p in parts),
                               "fired": fired, "answers_where_the_thought_rule_would_fire": stricter, "each": parts})
        print(f"{perf}: {sum(p['watched'] == 'thinking' for p in parts)} thoughts and {sum(p['watched'] == 'answer' for p in parts)} answers watched, "
              f"fires on {len(fired)}: {', '.join(fired) or 'none'}; the thought's rule on the answers: {', '.join(stricter) or 'none'}")
        for p in parts:
            if p["fires_after_token"] is not None:
                print(f"  {p['name']}: fires after {p['fires_after_token']} (block {p['block']}), periodic tail {p['periodic_tail']}")
    result["microseconds_a_token"] = round(spent / told * 1e6, 1)
    print(f"{told} tokens told, {result['microseconds_a_token']} microseconds a token (this PC, Python)")
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
