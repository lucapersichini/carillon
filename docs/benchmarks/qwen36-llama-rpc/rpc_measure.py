#!/usr/bin/env python3
"""THE MEASUREMENT of Qwen3.6-35B-A3B split across several machines with llama.cpp's RPC backend (the single-VM kit's llama_measure.py supplies the server wrapper, the rows and the parsers; this file only chooses what to run).
It runs ON THE HEAD NODE inside a detached systemd unit (rpc_jobs.py `rpc-start`), in the launch's smoke test on the tiny model through the servers of every node (`rpc-smoke`), and on the laptop in the rehearsal (rpc_rehearse.py).
Python 3.9, standard library only. Reads a spec (JSON) and writes ONE result file, rewritten after every step, so a stop in the middle keeps what was measured.

llama-server is started with `--rpc host:port,...` (every node's `ggml-rpc-server`, the head's own included) and `-ngl N`: the output layer and the last N-1 layers go to the servers, which hold them; the head keeps the first layers (3 of 40 with N=38) and sends the activations. The rows are the single-VM kit's, the ring's own prompts
as token ids (llama_inputs.json), greedy:
  one user, drafts OFF   chat 33 tokens x3 (128 written), the first coding prompts, reads of 4,000 and 16,000 tokens (each then writes 128)
  users, drafts OFF      8 users at once (slots), 128 tokens each
  one user, drafts ON    the model's own MTP head (n=3) through the same servers: chat, coding, the 4,000-token read; if llama.cpp cannot do this over RPC the step says so and nothing else is lost
Every step has a time allowance; a step that runs out of time stops where it is and says how far it got. Nothing is claimed here: the file holds numbers, settings, the programs' own output and what was not measured."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llama_measure as m      # noqa: E402


def rpc_flags(spec):
    return ['--rpc', ','.join(spec['servers']), '-ngl', str(spec['ngl']), '--no-webui', '-cram', '0', '-lv', '4', '--fit', 'off']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    spec['lib_flags'] = {'llama': dict(fa_values=[1], server_extra=rpc_flags(spec), knobs=[])}
    out_path = Path(spec['out']) / ('%s.json' % spec['name'])
    Path(spec['out']).mkdir(parents=True, exist_ok=True)
    Path(spec['work']).mkdir(parents=True, exist_ok=True)
    os.chdir(spec['work'])
    out = m.Out(out_path, dict(schema='mesh-llama-rpc-v1', name=spec['name'], target=spec['target'], rehearsal=bool(spec.get('rehearse')), started=m.NOW(), spec={k: v for k, v in spec.items() if k not in ('inputs',)},
                               complete=False, steps=[], notes=[]))
    ctx = m.Ctx(spec, out)
    m.environment(ctx)
    signal.signal(signal.SIGTERM, lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        model = spec['models'][0]
        model['name'] = Path(model['path']).name
        threads = spec['threads']
        choice = dict(generation=dict(threads=threads, fa=1, knobs={}), generation_row=dict(threads=threads, flash_attn=1), prompt=dict(threads=threads, batch=2048, ubatch=512), knobs={}, log=[])
        lim = ctx.lim
        total = ctx.left()
        n_users = len(ctx.inputs['users']['prompts'])
        rows = [('chat', 3, lim['chat_tokens']), ('coding', lim['coding_prompts'], lim['coding_tokens'])] + [('read', s, lim['read_reps'][str(s)], lim['chat_tokens']) for s in lim['read_sizes']]
        short_rows = [('chat', 3, lim['chat_tokens']), ('coding', lim['coding_prompts'], lim['coding_tokens'])] + [('read', min(lim['read_sizes']), 1, lim['chat_tokens'])]
        draft = dict(name='mtp-q8-n%d' % spec['spec_n_max'], type='draft-mtp', n_max=spec['spec_n_max'], draft=spec['drafts']['mtp_q8'], draft_file='mtp-q8')
        m.step(ctx, 'one user, drafts off', total * 0.38, lambda dl: m.one_user(ctx, 'llama', model, choice, 'rpc one user (drafts off)', None, rows, max(60, dl - time.monotonic())))
        m.step(ctx, 'users %d, drafts off' % n_users, total * 0.14, lambda dl: m.users(ctx, 'llama', model, choice, 'rpc users (drafts off)', None, max(60, dl - time.monotonic()), lim.get('users_reps', 1)))
        m.step(ctx, 'one user, drafts on (MTP n=%d)' % spec['spec_n_max'], total * 0.38, lambda dl: m.one_user(ctx, 'llama', model, choice, 'rpc one user (drafts on)', draft, short_rows, max(60, dl - time.monotonic())))
    except BaseException as e:      # noqa: BLE001
        out.set('stopped_by', '%s: %s' % (type(e).__name__, e))
    out.set('finished', m.NOW())
    out.set('seconds', round(time.monotonic() - ctx.begin, 1))
    out.set('complete', True)
    print('measurement written', out_path, flush=True)


if __name__ == '__main__':
    main()
