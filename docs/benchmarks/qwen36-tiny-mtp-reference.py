"""The MTP DRAFT HEAD of Qwen3.5/3.6 on the tiny checkpoint of `qwen36-tiny-reference.py`, with random weights, and what the head gives: what the Rust head is checked against (PERF-280).

transformers does not implement the head (it ignores `mtp.*` when it loads), so it is put together here from transformers' own decoder layer, norm and linear parts, in the order vLLM runs it
(`qwen3_5_mtp.py` and its speculator, read 2026-11-30):
  - at every position P of the sequence the head takes the NEXT token's embedding and the main model's hidden state at P after its final norm, each through its own norm, joins them (embedding first) and
    projects them back to the hidden size (`mtp.fc`);
  - one full-attention layer with its experts, causal over the head's OWN keys and values of positions 0..P, rotary positions as the main model's;
  - `mtp.norm`, then the main model's output head: the logits of the token at P + 2;
  - to draft further, the next input at P + 1 is the token just drafted and the head's own output after `mtp.norm`.
The weights are in the published names (`mtp.fc.weight`, `mtp.layers.0.*`, `mtp.pre_fc_norm_*.weight`, `mtp.norm.weight`).

Written beside the tiny checkpoint: mtp.safetensors (the head's weights, BF16) and mtp_reference.safetensors (`ref_mtp.out` and `ref_mtp.logits` for positions 0..N-2 of the reference's ids; `ref_mtp.first`,
the token after them; `ref_mtp.chain`, 4 tokens drafted from position N-1; `ref_mtp.chain_out` and `ref_mtp.chain_logits`).

Usage: python -I qwen36-tiny-mtp-reference.py TINY_DIR      (torch (CPU) and transformers with `qwen3_5_moe`; run on 2026-11-30 with torch 2.15.0 and transformers 5.24.1)
"""
import json
import os
import sys
from pathlib import Path

CHAIN = 4


def main():
    out = Path(sys.argv[1]).resolve()
    for var, value in dict(HF_HOME=out / ".hf", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false").items():
        os.environ[var] = str(value)
    import torch
    from safetensors.torch import load_file, save_file
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer, Qwen3_5MoeForCausalLM, Qwen3_5MoeRMSNorm

    torch.set_num_threads(1)
    text = json.loads((out / "config.json").read_text(encoding="utf-8"))["text_config"]
    cfg = Qwen3_5MoeTextConfig(**{k: v for k, v in text.items() if k not in ("model_type", "dtype")})
    cfg._attn_implementation = "eager"
    model = Qwen3_5MoeForCausalLM(cfg).float().eval()
    published = {**load_file(str(out / "model.safetensors"))}
    state = {(k if k.startswith("lm_head.") else "model." + k[len("model.language_model."):]): v.float() for k, v in published.items()}
    model.load_state_dict(state)
    reference = load_file(str(out / "reference.safetensors"))
    ids, hidden, greedy = reference["ids"].long(), reference["final"].float(), reference["greedy"].long()
    n, h = ids.numel(), cfg.hidden_size

    full = cfg.layer_types.index("full_attention")
    gen = torch.Generator().manual_seed(13)
    layer = Qwen3_5MoeDecoderLayer(cfg, full).float().eval()
    fc = torch.nn.Linear(2 * h, h, bias=False)
    norms = {name: Qwen3_5MoeRMSNorm(h, eps=cfg.rms_norm_eps) for name in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm")}

    def randn(*shape):
        return torch.randn(*shape, generator=gen)

    with torch.no_grad():
        named = [("layers.0." + name, p) for name, p in layer.named_parameters()] + [("fc.weight", fc.weight)] + [(name + ".weight", norm.weight) for name, norm in norms.items()]
        for name, p in named:
            if "norm" in name and p.ndim == 1:
                p.copy_(0.15 * randn(*p.shape))
            elif name.endswith("mlp.gate.weight"):
                p.copy_(0.6 * randn(*p.shape))
            elif p.ndim >= 2:
                p.copy_(randn(*p.shape) / p.shape[-1] ** 0.5)
            else:
                raise SystemExit("no rule for the parameter %s of shape %s" % (name, tuple(p.shape)))
            p.copy_(p.bfloat16().float())
        save_file({"mtp." + name: p.detach().bfloat16().contiguous() for name, p in named}, str(out / "mtp.safetensors"), metadata={"format": "pt"})

        def head(tokens, states, positions):
            """The head over rows (the next token of each position and the hidden state there), causal over those rows."""
            embedded = model.model.embed_tokens(tokens)
            x = fc(torch.cat([norms["pre_fc_norm_embedding"](embedded), norms["pre_fc_norm_hidden"](states)], dim=-1)).unsqueeze(0)
            where = positions.view(1, 1, -1).expand(3, 1, -1)
            rotary = model.model.rotary_emb(x, where)
            length = x.shape[1]
            mask = torch.full((length, length), float("-inf")).triu(1).view(1, 1, length, length)
            y = layer(hidden_states=x, position_embeddings=rotary, attention_mask=mask, position_ids=positions.view(1, -1))
            y = y[0] if isinstance(y, tuple) else y
            return norms["norm"](y[0])

        # every position but the last: its next token is the sequence's
        out_rows = head(ids[1:], hidden[:-1], torch.arange(n - 1))
        logits = model.lm_head(out_rows)

        # the chain from the last position, whose next token is the main model's greedy one
        first = greedy[:1]
        tokens, states = torch.cat([ids[1:], first]), hidden.clone()
        chain, chain_out, chain_logits = [], [], []
        for step in range(CHAIN):
            rows = head(tokens, states, torch.arange(tokens.numel()))
            last = rows[-1]
            scores = model.lm_head(last)
            drafted = int(scores.argmax())
            chain.append(drafted)
            chain_out.append(last)
            chain_logits.append(scores)
            tokens = torch.cat([tokens, torch.tensor([drafted])])
            states = torch.cat([states, last.view(1, -1)])
        # the rows read at once give the bits of the rows read as the chain read them
        again = head(torch.cat([ids[1:], first]), hidden, torch.arange(n))
        gap = float((again[:n - 1] - out_rows).abs().max())
        assert gap < 1e-5, ("a row does not depend only on the rows before it", gap)

    save_file({"ref_mtp.out": out_rows.float().contiguous(), "ref_mtp.logits": logits.float().contiguous(), "ref_mtp.first": first.to(torch.int32).contiguous(),
               "ref_mtp.chain": torch.tensor(chain, dtype=torch.int32), "ref_mtp.chain_out": torch.stack(chain_out).float().contiguous(), "ref_mtp.chain_logits": torch.stack(chain_logits).float().contiguous()},
              str(out / "mtp_reference.safetensors"))
    top2 = torch.topk(logits, 2, dim=-1).values
    margins = torch.topk(torch.stack(chain_logits), 2, dim=-1).values
    print("head weights", sorted("mtp." + name for name, _ in named))
    print("chain", chain, "first", first.tolist())
    print("smallest margin of the top choice: %.2e over the positions, %.2e in the chain; causal gap %.1e" % (float((top2[:, 0] - top2[:, 1]).min()), float((margins[:, 0] - margins[:, 1]).min()), gap))
    print("files", {p.name: p.stat().st_size for p in out.iterdir() if p.is_file()})


if __name__ == "__main__":
    main()
