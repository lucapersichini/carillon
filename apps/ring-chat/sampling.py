"""How the ring chooses the tokens of an answer: the likeliest (`greedy`), or drawn as the model's makers advise (`model`).

A drawn token is a function of the model's probabilities at its position, a seed and the position (`mesh_engine::choice`):
the drafts the ring verifies give the very tokens it would write without them, alone or beside other requests, on every
node. A draft is taken when it is the token drawn, so drawing costs speed where the model is unsure (PERF-364).

With `model`, a request's own `temperature`, `top_p`, `top_k` and `seed` replace the advised ones; `temperature: 0` takes
the likeliest token. A request that names no seed gets a new one: asked twice, it may be answered differently.
"""

import secrets

# the model card's advice for Qwen3.6-35B-A3B ("Best Practices"), without the presence penalty, which the ring does not
# apply: thinking for precise coding tasks (temperature 0.6, top-p 0.95, top-k 20, no presence penalty), and the instruct
# (no thinking) mode (temperature 0.7, top-p 0.8, top-k 20; the card adds a presence penalty of 1.5). The card's thinking
# for general tasks (temperature 1.0, as generation_config.json) needs a presence penalty of 1.5 as well.
THINKING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
NO_THINKING = {"temperature": 0.7, "top_p": 0.80, "top_k": 20}
# the node's: the most candidates a token is drawn from (`mesh_engine::choice::MOST_TOP_K`)
MOST_TOP_K = 64
MODES = ("greedy", "model")


class Unusable(ValueError):
    """A request's sampling setting the ring cannot use."""


def _number(body, key):
    value = body.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Unusable(f"{key} is a number")
    return value


def choose(body, thinking, mode):
    """The `"sample"` of the ring's requests for a chat request `body`, or None for the likeliest token. `thinking`:
    whether the answer thinks first; `mode`: one of `MODES`."""
    if mode == "greedy":
        return None
    advised = THINKING if thinking else NO_THINKING
    temperature = _number(body, "temperature")
    top_p = _number(body, "top_p")
    top_k = _number(body, "top_k")
    seed = body.get("seed")
    if temperature is not None and not 0 <= temperature <= 2:
        raise Unusable("temperature is 0 to 2")
    if top_p is not None and not 0 < top_p <= 1:
        raise Unusable("top_p is above 0, at most 1")
    if top_k is not None and top_k != int(top_k):
        raise Unusable("top_k is a whole number")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise Unusable("seed is a whole number")
    temperature = advised["temperature"] if temperature is None else temperature
    top_k = advised["top_k"] if top_k is None else int(top_k)
    if temperature == 0 or top_k == 1:
        return None
    # no top-k (0 or -1, as some servers take it), or more than the node draws from: its most
    top_k = MOST_TOP_K if top_k < 1 else min(top_k, MOST_TOP_K)
    return {"temperature": float(temperature), "top_k": top_k, "top_p": float(advised["top_p"] if top_p is None else top_p),
            "seed": secrets.randbits(64) if seed is None else seed % (1 << 64)}


def describe(sample):
    """The log's words for a request's choice (no text of the conversation)."""
    if sample is None:
        return "the likeliest tokens"
    return f"tokens drawn at temperature {sample['temperature']:g}, top-p {sample['top_p']:g}, top-k {sample['top_k']}"
