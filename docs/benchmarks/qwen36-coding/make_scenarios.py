"""The coding tasks as scenarios of the Qwen ring (`qwen-ring-node --scenarios`, the cloud kit of docs/benchmarks/cloud-kit-qwen36): each task's prompt through the model's own chat template, one user, greedy,
written until the model's end token or `--tokens`. Roadmap R7.

    D:/mesh-moe-scratch/qwen-ref-venv/Scripts/python.exe -I docs/benchmarks/qwen36-coding/make_scenarios.py [--variants default] [--tasks t01-run-length,...] [--tokens 2048] [--think] [--mixed] [--paired] [--gigabit]

`--mixed` puts the tasks in the order t01, t11, t21, t31, t02, t12, ...: a run cut short by its time limit then still has every tier in what it wrote. `--tokens` is at most 16,384 (the kit's limit).
`--paired` runs the variants task by task (each task's variants one after the other, in the order given for the 1st, 3rd, ... task and mirrored for the others), so that a launch's slow stretches fall on both
(PERF-309); without it every task of one variant comes before the next variant.
`--gigabit` makes every scenario's links an emulated 1 Gbit/s card (1,500-byte MTU, a switch; datagrams of 1,436 bytes; the settings of PERF-359's runs), the reference network; without it the ring
runs at the cloud network's own speed (PERF-361 and PERF-362 did).

Variants (several are run in the order given; `exact` must come before the others, as the node keeps its integer kernel once a scenario has asked for it):
    default   what the program does by default, with the 4-bit wire (the setting of the PERF-359 launch)
    exact     BF16 weights, float32 sums and wire (`int` none, `more` none, `wire` f32): the path checked against transformers in PERF-360
    drawn     as default, the tokens drawn as `ring_chat.py --sample model` draws them (apps/ring-chat/sampling.py: with `--think` temperature 0.6, top-p 0.95, top-k 20; without, 0.7, 0.8, 20), a seed of
              its own for each task (its place in the list, from 1) so that a run can be written again (PERF-364)
Without `--think` the template's thinking is off (an empty <think></think>, as `enable_thinking=False`): one direct answer. The scenarios go to .local-lab/qwen36/scenarios.json (what the kit sends) and
the list of what is what to .local-lab/qwen36-coding/scenarios-manifest.json (read by score.py). Needs the pinned tokenizer files in .local-lab/qwen36/download and transformers."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import harness  # noqa: E402

TOKENIZER_SHA256 = '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'   # the pinned revision's tokenizer.json (as the kit's make_inputs.py)
VARIANTS = {'default': dict(wire='int4'), 'exact': dict(int='none', more='none', wire='f32'), 'drawn': dict(wire='int4')}
# the model card's settings as the chat interface asks them (apps/ring-chat/sampling.py: THINKING, NO_THINKING)
DRAWN = {True: dict(temperature=0.6, top_p=0.95, top_k=20), False: dict(temperature=0.7, top_p=0.8, top_k=20)}
# an emulated 1 Gbit/s card, as the gigabit scenarios of the PERF-359 launch
GIGABIT = dict(link=dict(mbps=1000, mtu=1500, switch=True), datagram=1436, min_datagrams=1)
ASK = ("\n\nReply with the complete solution in one ```python code block: the standard library only, no example usage, no tests, no input() or printing at import time.")
ASK_FIX = "\n\nReply with the complete corrected module in one ```python code block."


def main():
    args = sys.argv[1:]

    def value(flag, default):
        return args[args.index(flag) + 1] if flag in args else default
    variants = value('--variants', 'default').split(',')
    tokens = int(value('--tokens', '2048'))
    think = '--think' in args
    if any(v not in VARIANTS for v in variants) or ('exact' in variants and variants[0] != 'exact'):
        raise SystemExit('variants: %s, exact first' % ', '.join(VARIANTS))
    if '--paired' in args and 'exact' in variants:
        raise SystemExit('--paired does not go with exact: once a scenario has the integer kernel, the next cannot be exact')
    tasks = harness.load_tasks()
    if '--tasks' in args:
        wanted = value('--tasks', '').split(',')
        by_id = {t.ID: t for t in tasks}
        tasks = [by_id[i] for i in wanted]
    if '--mixed' in args:
        tiers = [[t for t in tasks if t.TIER == k] for k in (1, 2, 3, 4)]
        tasks = [t for row in zip(*tiers) for t in row] + [t for tier in tiers for t in tier[min(map(len, tiers)):]]
    from transformers import AutoTokenizer
    directory = ROOT / '.local-lab' / 'qwen36' / 'download'
    assert hashlib.sha256((directory / 'tokenizer.json').read_bytes()).hexdigest() == TOKENIZER_SHA256, 'download/tokenizer.json is not the pinned one'
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    generation = json.loads((directory / 'generation_config.json').read_text(encoding='utf-8'))
    stop = generation['eos_token_id'] if isinstance(generation['eos_token_id'], list) else [generation['eos_token_id']]
    scenarios, manifest = [], []
    if '--paired' in args:
        order = [(variant, k, t) for k, t in enumerate(tasks) for variant in (variants if k % 2 == 0 else variants[::-1])]
    else:
        order = [(variant, k, t) for variant in variants for k, t in enumerate(tasks)]
    for variant, k, t in order:
        # the way to answer, unless the task's own prompt already says it (the bug-fixing tasks do)
        text = t.PROMPT.strip() + ('' if 'code block' in t.PROMPT else ASK_FIX if t.TIER == 4 else ASK)
        ids = list(tokenizer.apply_chat_template([dict(role='user', content=text)], add_generation_prompt=True, tokenize=True, return_dict=False, enable_thinking=think))
        name = '%s.%s' % (variant, t.ID)
        sample = dict(sample=dict(DRAWN[think], seed=k + 1)) if variant == 'drawn' else {}
        network = GIGABIT if '--gigabit' in args else {}
        scenarios.append(dict(name=name, prompt=ids, tokens=tokens, stop=stop, **VARIANTS[variant], **sample, **network))
        manifest.append(dict(scenario=name, task=t.ID, tier=t.TIER, variant=variant, prompt_tokens=len(ids), think=think,
                             task_sha256=hashlib.sha256(t.PATH.read_bytes()).hexdigest(), **sample))
    if not 1 <= len(scenarios) <= 40:
        raise SystemExit('%d scenarios: the ring takes 1 to 40 in a run' % len(scenarios))
    data = json.dumps(scenarios).encode('utf-8')
    out = ROOT / '.local-lab' / 'qwen36' / 'scenarios.json'
    out.write_bytes(data)
    record = ROOT / '.local-lab' / 'qwen36-coding' / 'scenarios-manifest.json'
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(dict(scenarios_sha256=hashlib.sha256(data).hexdigest(), tokens=tokens, think=think, mixed='--mixed' in args, paired='--paired' in args, gigabit='--gigabit' in args, variants=variants, stop=stop,
                                      entries=manifest), indent=1),
                      encoding='utf-8')
    print(len(scenarios), 'scenarios;', 'prompt tokens %d to %d;' % (min(m['prompt_tokens'] for m in manifest), max(m['prompt_tokens'] for m in manifest)), 'written', out, 'and', record)


if __name__ == '__main__':
    main()
