"""How many tokens a pass would a small draft model keep on the texts that Qwen3-30B-A3B generated in the cloud? (ADR 0100, after PERF-157; local, no cloud)

The second launch of ADR 0100 left four distinct greedy generations of the 30B (a plain completion, a quotation, code, prose; 32 tokens each, in the session peer's reports, as token
ids). Qwen3-0.6B shares the 30B's vocabulary (151,936), so its greedy rollouts can be compared with those ids directly: the speculative loop of `generate_speculative` is simulated
exactly. After the target's first token, the draft proposes K tokens from the context so far; the pass confirms the longest prefix equal to the target's own next tokens and adds the
target's token after it; the context advances by that many tokens. Tokens a pass = tokens generated after the first / passes.

Only PyTorch and the standard library are used (the weights are read from the safetensors file by hand). The forward is a plain Qwen3 decoder: RMSNorm, grouped-query attention with a
norm on each query and key head, rotary embedding of the rotate-half kind, SwiGLU, tied embeddings. Run: `py -3 benchmarks/qwen3-draft-acceptance.py DIR TARGETS_JSON`.

A reading of four 32-token generations is a sample of 128 tokens: it gives an order of magnitude by kind of text, not a rate.
"""
import json
import math
import struct
import sys
import time

import torch


def load_safetensors(path):
    with open(path, 'rb') as f:
        data = f.read()
    (header_size,) = struct.unpack('<Q', data[:8])
    header = json.loads(data[8:8 + header_size])
    base = 8 + header_size
    tensors = {}
    for name, info in header.items():
        if name == '__metadata__':
            continue
        assert info['dtype'] == 'BF16', (name, info['dtype'])
        start, end = info['data_offsets']
        count = (end - start) // 2
        flat = torch.frombuffer(bytearray(data[base + start:base + end]), dtype=torch.bfloat16, count=count)
        tensors[name] = flat.reshape(info['shape']).to(torch.float32)
    return tensors


class Qwen3:
    def __init__(self, directory):
        config = json.load(open(directory + '/config.json'))
        self.layers = config['num_hidden_layers']
        self.heads, self.kv_heads, self.head_dim = config['num_attention_heads'], config['num_key_value_heads'], config['head_dim']
        self.eps, self.theta = config['rms_norm_eps'], config['rope_theta']
        self.w = load_safetensors(directory + '/model.safetensors')
        inv = 1.0 / (self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.inv_freq = inv
        self.reset()

    def reset(self):
        self.cache = [[None, None] for _ in range(self.layers)]
        self.length = 0

    def truncate(self, length):
        for layer in self.cache:
            if layer[0] is not None:
                layer[0], layer[1] = layer[0][:, :length], layer[1][:, :length]
        self.length = length

    def rms(self, x, weight):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * weight

    def rope(self, x, positions):
        # x: [heads, n, head_dim]; the rotate-half form
        angles = positions[:, None].float() * self.inv_freq[None, :]
        cos, sin = torch.cos(angles).repeat(1, 2), torch.sin(angles).repeat(1, 2)
        half = self.head_dim // 2
        rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
        return x * cos + rotated * sin

    @torch.no_grad()
    def forward(self, tokens):
        """Feeds `tokens` after the cached context; returns the logits of the last one."""
        w, n = self.w, len(tokens)
        positions = torch.arange(self.length, self.length + n)
        x = w['model.embed_tokens.weight'][torch.tensor(tokens)]
        for i in range(self.layers):
            p = f'model.layers.{i}.'
            h = self.rms(x, w[p + 'input_layernorm.weight'])
            q = (h @ w[p + 'self_attn.q_proj.weight'].T).view(n, self.heads, self.head_dim).transpose(0, 1)
            k = (h @ w[p + 'self_attn.k_proj.weight'].T).view(n, self.kv_heads, self.head_dim).transpose(0, 1)
            v = (h @ w[p + 'self_attn.v_proj.weight'].T).view(n, self.kv_heads, self.head_dim).transpose(0, 1)
            q, k = self.rms(q, w[p + 'self_attn.q_norm.weight']), self.rms(k, w[p + 'self_attn.k_norm.weight'])
            q, k = self.rope(q, positions), self.rope(k, positions)
            ck, cv = self.cache[i]
            ck = k if ck is None else torch.cat([ck, k], dim=1)
            cv = v if cv is None else torch.cat([cv, v], dim=1)
            self.cache[i] = [ck, cv]
            group = self.heads // self.kv_heads
            keys, values = ck.repeat_interleave(group, dim=0), cv.repeat_interleave(group, dim=0)
            scores = (q @ keys.transpose(1, 2)) / math.sqrt(self.head_dim)
            total = ck.shape[1]
            mask = torch.arange(total)[None, :] > (positions[:, None] + 0)  # key position > query position
            scores = scores.masked_fill(mask[None], float('-inf'))
            attended = (torch.softmax(scores, dim=-1) @ values).transpose(0, 1).reshape(n, self.heads * self.head_dim)
            x = x + attended @ w[p + 'self_attn.o_proj.weight'].T
            h = self.rms(x, w[p + 'post_attention_layernorm.weight'])
            gate = torch.nn.functional.silu(h @ w[p + 'mlp.gate_proj.weight'].T) * (h @ w[p + 'mlp.up_proj.weight'].T)
            x = x + gate @ w[p + 'mlp.down_proj.weight'].T
        self.length += n
        last = self.rms(x[-1:], w['model.norm.weight'])
        return (last @ w['model.embed_tokens.weight'].T)[0]


def simulate(draft, prompt, target, k):
    """Passes needed to produce `target` after its first token, with greedy drafts of `k` tokens."""
    draft.reset()
    context = list(prompt) + [target[0]]
    next_logits = draft.forward(context)  # the draft has read the prompt and the target's first token
    index, passes, accepted_total, first_hits, proposed_first = 1, 0, 0, 0, 0
    while index < len(target):
        # k greedy tokens from the context, then the cache goes back to the context
        base = draft.length
        guesses = []
        logits = next_logits
        for step in range(k):
            token = int(torch.argmax(logits))
            guesses.append(token)
            if step + 1 < k:
                logits = draft.forward([token])
        draft.truncate(base)
        truth = target[index:index + k + 1]
        accepted = 0
        while accepted < k and accepted < len(truth) - 1 and guesses[accepted] == truth[accepted]:
            accepted += 1
        proposed_first += 1
        first_hits += int(guesses[0] == truth[0])
        gained = min(accepted + 1, len(target) - index)
        passes += 1
        accepted_total += accepted
        # the draft reads the tokens the target kept
        kept = target[index:index + gained]
        next_logits = draft.forward(kept)
        index += gained
    return dict(passes=passes, tokens_per_pass=(len(target) - 1) / passes, mean_accepted=accepted_total / passes, first_guess_right=first_hits / proposed_first)


def main():
    directory, targets_path = sys.argv[1], sys.argv[2]
    torch.set_num_threads(4)
    started = time.time()
    draft = Qwen3(directory)
    print(f'loaded in {time.time() - started:.1f} s; layers {draft.layers}, heads {draft.heads}/{draft.kv_heads}')
    targets = json.load(open(targets_path))
    names = ['plain completion', 'quotation', 'code', 'prose']
    # A sanity check of the forward, and the first-token agreement without any chain: the draft reads the text one token at a time and its argmax is compared with the 30B's next token.
    for entry, name in zip(targets, names):
        context = list(entry['prompt']) + list(entry['generated'])
        draft.reset()
        argmaxes = [int(torch.argmax(draft.forward([token]))) for token in context]
        first = len(entry['prompt']) - 1
        agree = sum(1 for t in range(first, len(context) - 1) if argmaxes[t] == context[t + 1])
        print(f"{name:<18} teacher-forced: the draft's next token equals the 30B's {agree}/{len(context) - 1 - first} times")
    print()
    print(f'{"kind":<18}' + ''.join(f'  K={k:<2} tok/pass  acc/pass  1st right' for k in (3, 5, 8, 15)))
    results = {}
    for entry, name in zip(targets, names):
        row = f'{name:<18}'
        for k in (3, 5, 8, 15):
            r = simulate(draft, entry['prompt'], entry['generated'], k)
            results[(name, k)] = r
            row += f'  {r["tokens_per_pass"]:>14.2f}  {r["mean_accepted"]:>8.2f}  {r["first_guess_right"]:>8.2f}'
        print(row)
    print('\nspent', f'{time.time() - started:.0f} s')


if __name__ == '__main__':
    main()
