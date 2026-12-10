"""The brake on a thinking that goes round in circles (roadmap R7).

With its thinking on and the likeliest token always taken (the ring's only choice), Qwen3.6 sometimes writes one block of
its thinking again and again, to the limit set for the answer: in the coding check 3 of 25 thinkings did so (PERF-362), and the
original model, given the same text, holds the same loops (PERF-363). Nothing comes out of such an answer but the loop.

The interface watches the thinking as it is written (`LoopWatch`): when its last tokens are one block written three
times in a row (a block of 1 to 2,048 tokens, the three copies together at least 64 tokens), the thinking is closed
from outside: after the next piece the ring writes, the interface gives the ring the words with which the model's makers
stop a thinking (`CLOSING_WORDS`, from the Qwen3 technical report, section 4.3, "Thinking Budget") and the end of the
thinking, and the model writes its answer after them. The closing words are part of the answer's thought as the caller
gets it and as the history holds it. Once a request.

The answer (after the thought, or without one; tool calls included) has no limit but the context, so it is watched too,
with a higher bar (`ANSWER_LEAST_TOKENS`): one block three times in a row over at least 1,024 tokens, and the writing
stops after the piece being written, as an answer cut at a limit (`finish_reason` "length").

Measured on the 25 thinkings of PERF-362, their 4 answers, and the 40 answers without thinking of PERF-361
(`check_loop_brake.py` in docs/benchmarks/qwen36-coding): it fires on the three exact loops of the thinking and on
nothing else. Whether the model then answers well is not measured (no ring was run with it); no looping answer was seen,
so the answer's bar is not tried on a real one.
"""

import collections

# the longest block looked for, in tokens: the loops seen were of 73, 116 and 374
LONGEST_BLOCK = 2048
# how many copies in a row make a loop, and the fewest tokens they take together: shorter repeats ("====", a few spaces)
# are ordinary text. The thinkings that did not loop reached at most 2.05 copies over 32 tokens or more
COPIES = 3
LEAST_TOKENS = 64
# the answer after the thought (and an answer without thinking, tool calls included) has no limit but the context: when it
# writes one block three times in a row over at least this many tokens it is stopped, as an answer cut at a limit. The bar
# is high because an answer may repeat on purpose (rows of a table, lines of a file); none of the 44 answers with code of
# PERF-361 and PERF-362 repeated a block three times over even 64 tokens
ANSWER_LEAST_TOKENS = 1024
# the model's makers' words when they stop a thinking (Qwen3 technical report, 2505.09388, section 4.3); there they are
# followed by "</think>.", here by the end of thinking as the chat template writes it ("\n</think>\n\n")
CLOSING_WORDS = "Considering the limited time by the user, I have to give the solution based on the thinking directly now."


def closing_ids(fmt):
    """The ids given to the ring to close a thinking: the words, then the end of thinking as the chat template writes it."""
    return fmt.encode(f"\n\n{CLOSING_WORDS}\n") + [fmt.end_think] + fmt.encode("\n\n")


class LoopWatch:
    """Told the tokens of a thinking one at a time, says when they end in one block written `copies` times in a row.

    For each block length it keeps how many of the last tokens equal the token that many places before them: a run of r
    such tokens for length p is a block of p written (r + p) / p times. Only the lengths at which the new token was
    written before (within `longest`) can go on, so a token costs as many steps as it appears in the last `longest`."""

    def __init__(self, longest=LONGEST_BLOCK, copies=COPIES, least=LEAST_TOKENS):
        self.longest, self.copies, self.least = longest, copies, least
        self.count = 0
        # where each token was written among the last `longest`, and the runs by block length
        self.seen = collections.defaultdict(collections.deque)
        self.runs = {}
        # once found: (the block's length in tokens, the tokens told up to then)
        self.found = None

    def push(self, token):
        """Whether the tokens told so far, this one included, end in a loop. Once found it stays found."""
        if self.found is not None:
            return True
        at = self.count
        self.count += 1
        places = self.seen[token]
        while places and at - places[0] > self.longest:
            places.popleft()
        runs = {}
        # the shortest block first: a block written six times is also its double written three times
        for place in reversed(places):
            length = at - place
            run = self.runs.get(length, 0) + 1
            runs[length] = run
            if run >= (self.copies - 1) * length and run + length >= self.least and self.found is None:
                self.found = (length, self.count)
        self.runs = runs
        places.append(at)
        return self.found is not None
