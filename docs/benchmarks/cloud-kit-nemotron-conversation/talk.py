"""Talk in words to a ring that keeps a conversation (`nemotron-ring-node --converse`), from the PC of node 0: your text is tokenised, only the NEW part is sent, and the model's answer is printed as it is written.
  python talk.py TOKENIZER_JSON [--address 127.0.0.1:7311] [--system TEXT] [--max-new 1024]
Type a message and press Enter. Commands: /new (start again), /mark (save this point), /back N (go back to a saved point), /quit (end the ring), /exit (leave the ring running).
The format is the model's own conversation format with thinking on (the reasoning is printed before the answer). One difference from the model's template: the reasoning of earlier turns stays in the conversation (the template
would take it out, which would mean reading the history again)."""
import argparse
import json
import socket
import sys

from tokenizers import Tokenizer

END_OF_TURN = 11


class Ring:
    def __init__(self, address):
        host, port = address.rsplit(':', 1)
        self.sock = socket.create_connection((host, int(port)), timeout=3600)
        self.lines = self.sock.makefile('r', encoding='utf-8')

    def ask(self, request, token=None):
        """Sends one request; calls `token` for every token written; returns the last line."""
        self.sock.sendall(json.dumps(request).encode() + b'\n')
        while True:
            answer = self.lines.readline()
            if not answer:
                raise SystemExit('the ring has closed the connection')
            line = json.loads(answer)
            if 'token' in line:
                token(line['token'])
            else:
                return line


def printer(tokenizer):
    """Prints the text of the tokens as they come (a character spread over two tokens waits for the second)."""
    ids, shown = [], ['']

    def token(i):
        ids.append(i)
        text = tokenizer.decode(ids, skip_special_tokens=False)
        if not text.endswith('�'):
            sys.stdout.write(text[len(shown[0]):].replace('<|im_end|>', ''))
            sys.stdout.flush()
            shown[0] = text

    return token


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('tokenizer')
    parser.add_argument('--address', default='127.0.0.1:7311')
    parser.add_argument('--system', default='')
    parser.add_argument('--max-new', type=int, default=1024)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    tokenizer = Tokenizer.from_file(args.tokenizer)
    assert tokenizer.token_to_id('<|im_end|>') == END_OF_TURN
    ring = Ring(args.address)
    ring.ask(dict(reset=True))
    started, closed, marks = False, True, []
    while True:
        try:
            text = input('\n> ')
        except EOFError:
            return
        if not text.strip():
            continue
        if text == '/exit':
            return
        if text == '/quit':
            print(ring.ask(dict(quit=True)))
            return
        if text == '/new':
            print(ring.ask(dict(reset=True)))
            started, closed, marks = False, True, []
            continue
        if text == '/mark':
            answer = ring.ask(dict(mark=True))
            print(answer)
            marks.append((started, closed))
            continue
        if text.startswith('/back '):
            number = text.split()[1]
            answer = ring.ask(dict(back=int(number) if number.isdigit() else -1))
            print(answer)
            if answer.get('ok') and number.isdigit() and int(number) < len(marks):
                started, closed = marks[int(number)]
                del marks[int(number) + 1:]
            continue
        turn = '<|im_start|>user\n' + text + '<|im_end|>\n<|im_start|>assistant\n<think>\n'
        # the first turn opens with the system message; a later one follows the model's own turn, which the ring has kept: closed by the model's own <|im_end|>, or by ours when it was cut at the most tokens
        turn = ('<|im_start|>system\n' + args.system + '<|im_end|>\n' if not started else ('\n' if closed else '<|im_end|>\n')) + turn
        ids = tokenizer.encode(turn, add_special_tokens=False).ids
        end = ring.ask(dict(append=ids, max_new=args.max_new, stop=[END_OF_TURN]), printer(tokenizer))
        if 'error' in end:
            print('refused:', end['error'])
            continue
        started, closed = True, end['stopped']
        print('\n[%d tokens read, %d written; first after %.1f s, %.1f s in all%s]' % (
            len(ids), end['tokens'], end['first_ms'] / 1000, end['ms'] / 1000, '' if end['stopped'] else '; stopped at the most tokens'))


if __name__ == '__main__':
    main()
