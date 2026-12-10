"""Writes the ring's scenarios of the coding quality check (`tasks.py`): each task as the model's own conversation format (rebuilt below from the checkpoint's `chat_template.jinja`, SHA-256 ab7813c3..., for the cases used here: a system
message, tools, one user message, the generation prompt with thinking on), tokenised with the pinned `tokenizer.json`. Each task twice: the REFERENCE (the BF16 share on the 4-byte wire, the model as it is) and the PRODUCT
(the integer stack of the base on the 8-bit wire); all references first (the stack cannot be taken off). Every answer ends at `<|im_end|>` (token 11) or after MAX_TOKENS. Names: q-task-ref / q-task-q8.
Run from the repository root: python docs/benchmarks/cloud-kit-nemotron-quality/make_scenarios.py [OUT]   (default .local-lab/nemotron-nano/scenarios.json; prints the sha256)."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
TOKENIZER = Path('.local-lab/nemotron-nano/tokenizer/tokenizer.json')
TOKENIZER_SHA256 = '623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7'
END_OF_TURN = 11
MAX_TOKENS = 1200

spec = importlib.util.spec_from_file_location('quality_tasks', HERE / 'tasks.py')
tasks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tasks)

# the template's text after the tools' list, word for word
CALL_FORMAT = ('\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\n'
               'This is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within '
               '<tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question '
               'like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>')


def tools_block(tools):
    out = '# Tools\n\nYou have access to the following functions:\n\n<tools>'
    for t in tools:
        out += '\n<function>\n<name>%s</name>\n<description>%s</description>\n<parameters>' % (t['name'], t['description'].strip())
        for name, fields in t['parameters']['properties'].items():
            assert set(fields) <= {'type', 'description'}, 'only the fields rebuilt here'
            out += '\n<parameter>\n<name>%s</name>\n<type>%s</type>\n<description>%s</description>\n</parameter>' % (name, fields['type'], fields['description'].strip())
        assert set(t['parameters']) <= {'type', 'properties', 'required'} and set(t) <= {'name', 'description', 'parameters'}
        out += '\n<required>%s</required>\n</parameters>\n</function>' % json.dumps(t['parameters']['required'], ensure_ascii=False)
    return out + '\n</tools>' + CALL_FORMAT


def render(user, system='', tools=()):
    head = '<|im_start|>system\n' + system
    if tools:
        head += ('\n\n' if system else '') + tools_block(tools)
    return head + '<|im_end|>\n<|im_start|>user\n' + user + '<|im_end|>\n<|im_start|>assistant\n<think>\n'


def prompts():
    out = [(name, render(ask + tasks.ASK)) for name, ask, _ in tasks.CODING]
    return out + [(name, render(ask, tasks.SYSTEM, tasks.TOOLS)) for name, ask, _, _ in tasks.AGENT]


def tokenizer():
    assert hashlib.sha256(TOKENIZER.read_bytes()).hexdigest() == TOKENIZER_SHA256, 'the tokenizer is not the pinned one'
    return Tokenizer.from_file(str(TOKENIZER))


def scenarios():
    tk = tokenizer()
    ids = [(name, tk.encode(text, add_special_tokens=False).ids) for name, text in prompts()]
    assert tk.token_to_id('<|im_end|>') == END_OF_TURN
    for name, prompt in ids:
        assert prompt[0] == tk.token_to_id('<|im_start|>') and END_OF_TURN in prompt, name
    out = []
    for suffix, wire, parts in (('ref', 'f32', 'none'), ('q8', 'q8', 'base')):
        for name, prompt in ids:
            out.append(dict(name='q-%s-%s' % (name, suffix), prompt=prompt, tokens=MAX_TOKENS, wire=wire, int=parts, stop=[END_OF_TURN]))
    return out


if __name__ == '__main__':
    out = Path(sys.argv[1] if len(sys.argv) > 1 else '.local-lab/nemotron-nano/scenarios.json')
    data = json.dumps(scenarios(), separators=(',', ':')).encode()
    out.write_bytes(data)
    listed = json.loads(data)
    print(out.name, len(listed), 'scenarios,', len(data), 'bytes, sha256', hashlib.sha256(data).hexdigest())
    print('prompt tokens:', ', '.join('%s %d' % (s['name'][2:-4], len(s['prompt'])) for s in listed if s['name'].endswith('-ref')))
