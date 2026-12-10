"""Reads the results of the Qwen runs: the quality check's lines and the ring's sixteen results (speed per scenario, where a pass went, agreement, retransmissions), and the text of the continuations when the tokenizer
is there. Run from the repository root:
  python .local-lab/qwen36/summarize.py quality CAMPAIGN_DIR/results
  D:/mesh-moe-scratch/qwen-ref-venv/Scripts/python.exe -I .local-lab/qwen36/summarize.py ring CAMPAIGN_DIR/results [--text]"""
import json
from pathlib import Path
import sys

base = Path('.local-lab/qwen36')


def quality(directory):
    for r in json.loads((Path(directory) / 'quality-0.json').read_text()):
        if 'exact' in r:
            print('exact       text %(text)d: %(nll).3f nats a token (the model itself, %(tokens)d tokens)' % r['exact'])
        elif 'all' in r:
            a = r['all']
            print('%-14s ALL %5d positions: %+.4f nats (+-%.4f), KL %.5f, same top token %.1f%%  -> %s the rule' % (a['variant'], a['positions'], a['mean_nats'], a['se'], a['kl'], 100 * a['top_same'], a['rule']))


def ring(directory, text):
    from_files = sorted(Path(directory).glob('ring-qwen-ring-1-*.json'))
    docs = [json.loads(p.read_text()) for p in from_files]
    print('%d results' % len(docs))
    tokenizer = None
    if text:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(base / 'download', local_files_only=True)
    first = next(d for d in docs if d['node'] == 0)
    print('node 0: %.0f MiB resident, share read in %.0f s' % (first['rss_mib'], first['load_s']))
    for k, s in enumerate(first['scenarios']):
        streams = [d['scenarios'][k]['tokens'] for d in docs]
        p = s['per_pass_ms']
        print('%-24s %5.1f tok/s (p50 %.1f ms)  prompt %5d at %5.0f tok/s  per pass: mixer %.1f experts %.1f exchange %.1f head %.1f  resent %d  %s' % (
            s['name'], s['tokens_per_second'], s['decode_ms']['p50'], s['prompt_tokens'], s['prefill_tokens_per_second'], p['mixer'], p['experts'], p['exchange'], p['head'],
            sum(d['scenarios'][k]['links_delta']['retransmitted'] for d in docs), 'agree' if all(t == streams[0] for t in streams) else 'NODES DISAGREE'))
        if tokenizer is not None:
            print('    ' + tokenizer.decode(streams[0]).replace('\n', '\\n')[:600])


if __name__ == '__main__':
    if sys.argv[1] == 'quality':
        quality(sys.argv[2])
    else:
        ring(sys.argv[2], '--text' in sys.argv)
