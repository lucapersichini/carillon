"""Development binding-parity fixture for the pinned local OLMoE tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tokenizers-path',type=Path)
    args=p.parse_args()
    if args.tokenizers_path: sys.path.insert(0,str(args.tokenizers_path.resolve()))
    import tokenizers
    if tokenizers.__version__!='0.22.1': raise ValueError('requires tokenizers==0.22.1')
    started=time.perf_counter()
    data=(args.source/'tokenizer.json').read_bytes()
    sha=hashlib.sha256(data).hexdigest()
    if sha!='a094266ac6c4982efba277bc251349a5a6d6ad37efb39a2a90f53d8be2a40a40':
        raise ValueError('pinned tokenizer artifact mismatch')
    config=json.loads((args.source/'config.json').read_text(encoding='utf-8'))
    if config['vocab_size']!=50304 or config['eos_token_id']!=50279:
        raise ValueError('model vocabulary contract mismatch')
    tokenizer=tokenizers.Tokenizer.from_buffer(data)
    samples=[('empty',''),('natural-a','The sky is blue.'),('italian','Una rete di computer pu\u00f2 cooperare.'),
        ('composed','caf\u00e9'),('decomposed','cafe\u0301'),('whitespace','  text\twith\nspaces  '),
        ('code','fn main() { println!("hello"); }'),('numbers','0 123 3.14159 -42'),
        ('cjk','\u4f60\u597d\uff0c\u4e16\u754c'),('arabic','\u0645\u0631\u062d\u0628\u0627'),
        ('emoji','\U0001f469\u200d\U0001f4bb \U0001f680'),('eos-literal',tokenizer.id_to_token(50279)),
        ('padding-literal',tokenizer.id_to_token(1)),('nul','a\x00b')]
    cases=[]
    for name,text in samples:
        for add in (False,True):
            ids=tokenizer.encode(text,add_special_tokens=add).ids
            cases.append(dict(name=name,text=text,add_special_tokens=add,ids=ids,
                decoded=tokenizer.decode(ids,skip_special_tokens=False),
                decoded_skip_special=tokenizer.decode(ids,skip_special_tokens=True)))
    out=args.output.resolve();out.mkdir(exist_ok=False)
    shutil.copyfile(args.source/'tokenizer.json',out/'tokenizer.json')
    result=dict(schema='tokenizer-parity-v1',model='allenai/OLMoE-1B-7B-0924',
        revision='6d84c48581ece794365f2b8e9cfb043c68ade9c5',source_license='Apache-2.0',
        source_sha256=sha,source_bytes=len(data),tokenizers=tokenizers.__version__,model_vocabulary=50304,
        registered_tokens=tokenizer.get_vocab_size(with_added_tokens=True),eos_id=50279,pad_id=1,cases=cases)
    (out/'oracle.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    summary=dict(seconds=time.perf_counter()-started,cases=len(cases),
        expected_ids=sum(len(c['ids']) for c in cases),downloads=0,source_bytes=len(data))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))


if __name__=='__main__': main()
