"""Qwen3.6's chat format: from messages in the OpenAI chat shape to the model's token ids, and from the ids it writes
back to reasoning, answer and tool calls.

The tokenizer and the chat template are the files of the model's own revision, read from a folder the caller names.
"""

import json
import pathlib
import re

import jinja2
import jinja2.ext
import jinja2.sandbox
from tokenizers import Tokenizer

# marks a special token's text found inside a message, so that it is read as text and never as the token
_HIDDEN = re.compile("\ue000([0-9]+)\ue001")


class BadRequest(Exception):
    """A request that cannot be put in the model's format."""


class _Generation(jinja2.ext.Extension):
    """`{% generation %}` marks the model's own text for training; rendering keeps what is inside."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def _tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _refuse(message):
    raise BadRequest(message)


def _text(message):
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict) or not isinstance(part.get("text"), str):
                raise BadRequest("only text is supported: no images, audio or files")
            parts.append(part["text"])
        return "".join(parts)
    raise BadRequest("a message's content is text or a list of text parts")


def _arguments(value):
    """A tool call's arguments as the object the template wants."""
    if isinstance(value, str):
        try:
            value = json.loads(value or "{}")
        except ValueError:
            return {"arguments": value}
    return value if isinstance(value, dict) else {"arguments": value}


def normalize(messages):
    """The messages as the template takes them. It takes a system message only first: the leading ones are joined, and a
    later one goes in with the next user message (or stands as one of its own), so that nothing already read changes."""
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        raise BadRequest("messages is a list of messages")
    out, late, at = [], [], 0
    while at < len(messages) and messages[at].get("role") in ("system", "developer"):
        late.append(_text(messages[at]))
        at += 1
    if late:
        out.append({"role": "system", "content": "\n\n".join(t for t in late if t)})
        late = []

    def flush():
        if late:
            out.append({"role": "user", "content": "\n\n".join(late)})
            late.clear()

    for message in messages[at:]:
        role = message.get("role")
        if role in ("system", "developer"):
            late.append(_text(message))
        elif role == "user":
            out.append({"role": "user", "content": "\n\n".join([*late, _text(message)])})
            late.clear()
        elif role == "assistant":
            flush()
            entry = {"role": "assistant", "content": _text(message)}
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if isinstance(reasoning, str):
                entry["reasoning_content"] = reasoning
            calls = message.get("tool_calls") or []
            if calls:
                entry["tool_calls"] = []
                for call in calls:
                    function = call.get("function") if isinstance(call, dict) else None
                    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                        raise BadRequest("a tool call has a function with a name")
                    entry["tool_calls"].append({"function": {"name": function["name"], "arguments": _arguments(function.get("arguments"))}})
            out.append(entry)
        elif role == "tool":
            out.append({"role": "tool", "content": _text(message)})
        else:
            raise BadRequest(f"unknown role {role!r}")
    flush()
    return out


def canonical(message):
    """What tells two messages apart: not the thought, which a caller may drop, nor the spacing of a tool's arguments."""
    content = message.get("content") or ""
    if message["role"] == "assistant" and "</think>" in content:
        content = content.split("</think>")[-1]
    calls = [[c["function"]["name"], c["function"]["arguments"]] for c in message.get("tool_calls", [])]
    return json.dumps([message["role"], content.strip(), calls], ensure_ascii=False, sort_keys=True)


class QwenFormat:
    def __init__(self, folder):
        folder = pathlib.Path(folder)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        # the same tokenizer reading the special tokens' text as plain text, for what comes from messages
        self.plain = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.plain.encode_special_tokens = True
        self.specials = sorted((t.content for t in self.tokenizer.get_added_tokens_decoder().values() if t.special), key=len, reverse=True)
        environment = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_Generation, "jinja2.ext.loopcontrols"])
        environment.filters["tojson"] = _tojson
        environment.globals["raise_exception"] = _refuse
        self.template = environment.from_string((folder / "chat_template.jinja").read_text(encoding="utf-8"))
        ids = {name: self.tokenizer.token_to_id(name) for name in
               ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>")}
        missing = [name for name, value in ids.items() if value is None]
        if missing:
            raise ValueError(f"the tokenizer has no {', '.join(missing)}: not this model's files")
        self.im_start, self.im_end, self.end_of_text = ids["<|im_start|>"], ids["<|im_end|>"], ids["<|endoftext|>"]
        self.think, self.end_think = ids["<think>"], ids["</think>"]
        self.tool_call, self.end_tool_call = ids["<tool_call>"], ids["</tool_call>"]
        self.stop = [self.im_end, self.end_of_text]
        self.newline = self.encode("\n")
        self.assistant_start = [self.im_start, *self.encode("assistant\n")]

    def encode(self, text):
        return self.plain.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def _hide(self, value):
        if isinstance(value, str):
            for k, special in enumerate(self.specials):
                if special in value:
                    value = value.replace(special, f"\ue000{k}\ue001")
            return value
        if isinstance(value, list):
            return [self._hide(v) for v in value]
        if isinstance(value, dict):
            return {self._hide(k): self._hide(v) for k, v in value.items()}
        return value

    def _show(self, text):
        return _HIDDEN.sub(lambda m: self.specials[int(m.group(1))] if int(m.group(1)) < len(self.specials) else m.group(0), text)

    def units(self, messages, tools=None, thinking=True):
        """The prompt as the template's blocks of ids, each from one `<|im_start|>` to the next: the instructions, then a
        block a message (the results of tools called together share one), and last the start of the model's answer.
        `messages` are `normalize`d. Earlier thought is kept (`preserve_thinking`): without it the template changes
        text already read."""
        try:
            text = self.template.render(messages=self._hide(messages), tools=self._hide(tools) or None, add_generation_prompt=True,
                                        preserve_thinking=True, enable_thinking=thinking)
        except jinja2.TemplateError as why:
            raise BadRequest(f"the chat template refused the messages: {why}") from why
        except (TypeError, KeyError, AttributeError) as why:
            raise BadRequest(f"the chat template could not read the messages or tools: {why}") from why
        units = []
        for piece in re.split(r"(<\|im_start\|>|<\|im_end\|>)", text):
            if piece == "<|im_start|>":
                units.append([self.im_start])
            elif piece == "<|im_end|>":
                units[-1].append(self.im_end)
            elif piece:
                if not units:
                    raise BadRequest("this chat template does not start with a block")
                units[-1].extend(self.encode(self._show(piece)))
        return units

    def is_assistant(self, unit):
        return unit[: len(self.assistant_start)] == self.assistant_start


class _Text:
    """Turns ids that come one at a time into text: whole characters only, without the space at the two ends."""

    def __init__(self, decode):
        self.decode, self.ids, self.prefix, self.read, self.started, self.held = decode, [], 0, 0, False, ""

    def _tidy(self, new):
        text = self.held + new
        if not self.started:
            text = text.lstrip()
        body = text.rstrip()
        self.held = text[len(body):]
        self.started = self.started or bool(body)
        return body

    def push(self, token):
        self.ids.append(token)
        before, after = self.decode(self.ids[self.prefix: self.read]), self.decode(self.ids[self.prefix:])
        if len(after) <= len(before) or after.endswith("\ufffd"):
            return ""
        self.prefix, self.read = self.read, len(self.ids)
        return self._tidy(after[len(before):])

    def end(self):
        before, after = self.decode(self.ids[self.prefix: self.read]), self.decode(self.ids[self.prefix:])
        return self._tidy(after[len(before):])


def _value(raw, schema):
    """A parameter's text as the type the tool declares."""
    kinds = schema.get("type") if isinstance(schema, dict) else None
    kinds = [kinds] if isinstance(kinds, str) else list(kinds or [])
    if not kinds and isinstance(schema, dict):
        kinds = [s.get("type") for s in schema.get("anyOf", []) + schema.get("oneOf", []) if isinstance(s, dict)]
    if not kinds or "string" in kinds:
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return {"True": True, "False": False, "None": None}.get(raw.strip(), raw)


def parse_tool_call(block, tools):
    """The name and arguments written between `<tool_call>` and `</tool_call>`, or `None` if it is not one."""
    call = re.fullmatch(r"\s*<function=([^>\n]+)>(.*)</function>\s*", block, re.DOTALL)
    if call is None:
        return None
    name, body = call.group(1).strip(), call.group(2)
    declared = {}
    for tool in tools or []:
        function = tool.get("function", tool) if isinstance(tool, dict) else {}
        if function.get("name") == name:
            declared = (function.get("parameters") or {}).get("properties") or {}
    arguments, at = {}, 0
    # a value ends at the closing tag that the next parameter, or the end, follows: the value itself may hold one
    for parameter in re.finditer(r"<parameter=([^>\n]+)>(.*?)</parameter>(?=\s*(?:<parameter=|$))", body, re.DOTALL):
        if body[at: parameter.start()].strip():
            return None
        key, raw = parameter.group(1).strip(), parameter.group(2)
        raw = raw.removeprefix("\n").removesuffix("\n")
        arguments[key], at = _value(raw, declared.get(key)), parameter.end()
    return None if body[at:].strip() else (name, arguments)


class ReplyReader:
    """Reads the ids the model writes: gives ("reasoning", text) and ("content", text) as they come, and
    ("tool_call", (name, arguments)) when a call is closed."""

    def __init__(self, fmt, thinking, tools):
        self.fmt, self.tools = fmt, tools
        self.state = "reasoning" if thinking else "content"
        self.text = _Text(fmt.decode)
        self.block = []
        self.reasoning, self.content, self.calls = "", "", []

    def _emit(self, kind, text):
        if not text:
            return []
        if kind == "reasoning":
            self.reasoning += text
        else:
            self.content += text
        return [(kind, text)]

    def _close_text(self):
        events = self._emit(self.state, self.text.end())
        self.text = _Text(self.fmt.decode)
        return events

    def feed(self, token):
        if token in self.fmt.stop:
            return []
        if self.state == "tool":
            if token != self.fmt.end_tool_call:
                self.block.append(token)
                return []
            self.state = "content"
            written = self.fmt.decode(self.block)
            call = parse_tool_call(written, self.tools)
            self.block = []
            if call is None:
                return self._emit("content", f"<tool_call>{written}</tool_call>")
            self.calls.append(call)
            return [("tool_call", call)]
        if self.state == "reasoning" and token == self.fmt.end_think:
            events = self._close_text()
            self.state = "content"
            return events
        if token == self.fmt.tool_call:
            events = self._close_text()
            self.state = "tool"
            return events
        return self._emit(self.state, self.text.push(token))

    def end(self):
        """What is left when the writing ends: an unclosed tool call is given as text."""
        if self.state == "tool":
            self.state = "content"
            return self._emit("content", f"<tool_call>{self.fmt.decode(self.block)}")
        return self._close_text()

    def message(self):
        """The answer as a message of the history, as `normalize` would give it."""
        message = {"role": "assistant", "content": self.content, "reasoning_content": self.reasoning}
        if self.calls:
            message["tool_calls"] = [{"function": {"name": name, "arguments": arguments}} for name, arguments in self.calls]
        return message
