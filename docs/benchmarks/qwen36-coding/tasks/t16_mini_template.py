ID = "t16-mini-template"
TIER = 2
ENTRY = ["render"]
PROMPT = r"""Write a Python function `render(template: str, context: dict) -> str` for a tiny template language.

- Text outside tags is copied unchanged. A tag starts with `{{` and ends at the first `}}` after it; the tag is replaced by its value. A `{{` with no `}}` after it raises ValueError. A `}}` outside a tag is ordinary text.
- The two characters `\{{` (a backslash then `{{`) are output as `{{` (the backslash is dropped) and do not start a tag. Any other backslash is ordinary text.
- Inside a tag is a name, optionally followed by filters, each introduced by `|`: `{{ name }}`, `{{ user.name | upper | strip }}`. Whitespace around the name, around each filter and around `|` is ignored.
- A name is one or more parts joined by dots, with no spaces inside it; each part is a non-empty run of ASCII letters, digits and underscores. `user.name` means context["user"]["name"]: each part is looked up as a string key in the dict reached so far. If a part is missing, or the value reached so far is not a dict, raise KeyError.
- The value found is converted with str(), then the filters are applied from left to right. The filters are `upper`, `lower` and `strip` (the str methods of the same names) and `len` (the length of the string so far, written as a decimal number).
- A tag whose content does not follow these rules (an empty name, a bad part, an empty filter, an unknown filter) raises ValueError.

Examples: render("Hi {{ user.name | upper }}!", {"user": {"name": "ada"}}) == "Hi ADA!"; render("{{n|len}}", {"n": 12345}) == "5"; render(r"\{{ x }}", {}) == "{{ x }}"."""

REFERENCE = r'''
import re

_PART = re.compile(r"[A-Za-z0-9_]+")
_FILTERS = {
    "upper": str.upper,
    "lower": str.lower,
    "strip": str.strip,
    "len": lambda s: str(len(s)),
}


def render(template, context):
    out = []
    i = 0
    n = len(template)
    while i < n:
        if template.startswith("\\{{", i):
            out.append("{{")
            i += 3
        elif template.startswith("{{", i):
            j = template.find("}}", i + 2)
            if j < 0:
                raise ValueError("unclosed tag")
            out.append(_tag(template[i + 2:j], context))
            i = j + 2
        else:
            out.append(template[i])
            i += 1
    return "".join(out)


def _tag(body, context):
    pieces = [p.strip() for p in body.split("|")]
    parts = pieces[0].split(".")
    if not all(_PART.fullmatch(p) for p in parts):
        raise ValueError("bad name")
    for f in pieces[1:]:
        if f not in _FILTERS:
            raise ValueError("unknown filter")
    value = context
    for p in parts:
        if not isinstance(value, dict) or p not in value:
            raise KeyError(p)
        value = value[p]
    s = str(value)
    for f in pieces[1:]:
        s = _FILTERS[f](s)
    return s
'''

MUTANTS = [
    # filters applied right to left
    REFERENCE.replace('''    for f in pieces[1:]:
        s = _FILTERS[f](s)''', '''    for f in reversed(pieces[1:]):
        s = _FILTERS[f](s)'''),
    # a missing name renders as an empty string
    REFERENCE.replace('''        if not isinstance(value, dict) or p not in value:
            raise KeyError(p)
        value = value[p]''', '''        if not isinstance(value, dict) or p not in value:
            return ""
        value = value[p]'''),
    # no escape for \{{
    REFERENCE.replace(r'''        if template.startswith("\\{{", i):
            out.append("{{")
            i += 3
        elif template.startswith("{{", i):''', r'''        if template.startswith("{{", i):'''),
    # a regular expression: an unclosed tag stays as text, no escape
    r'''
import re

_FILTERS = {"upper": str.upper, "lower": str.lower, "strip": str.strip, "len": lambda s: str(len(s))}


def render(template, context):
    def one(m):
        pieces = [p.strip() for p in m.group(1).split("|")]
        parts = pieces[0].split(".")
        if not all(re.fullmatch(r"\w+", p) for p in parts):
            raise ValueError("bad name")
        value = context
        for p in parts:
            if not isinstance(value, dict) or p not in value:
                raise KeyError(p)
            value = value[p]
        s = str(value)
        for f in pieces[1:]:
            if f not in _FILTERS:
                raise ValueError("unknown filter")
            s = _FILTERS[f](s)
        return s
    return re.sub(r"\{\{(.*?)\}\}", one, template)
''',
    # unknown or empty filters are silently skipped
    REFERENCE.replace('''    for f in pieces[1:]:
        if f not in _FILTERS:
            raise ValueError("unknown filter")
''', '''    pieces = [pieces[0]] + [f for f in pieces[1:] if f in _FILTERS]
'''),
]


def check(ns):
    render = ns["render"]

    ctx = {
        "user": {"name": "ada", "id": 7, "tags": {"lang": " Py "}},
        "n": 12345,
        "word": "MiXeD",
        "pad": "  hi  ",
        "none": None,
        "a_1": "under",
        "0": "zero",
        "flat": "text",
    }
    cases = [
        ("Hi {{ user.name | upper }}!", "Hi ADA!"),
        ("{{n|len}}", "5"),
        ("{{n}}", "12345"),
        ("plain text", "plain text"),
        ("", ""),
        ("{{word}}-{{ word|lower }}-{{word | upper}}", "MiXeD-mixed-MIXED"),
        ("[{{ pad }}][{{pad|strip}}][{{ pad | len }}][{{ pad | strip | len }}]", "[  hi  ][hi][6][2]"),
        ("{{ word | lower | upper }}", "MIXED"),
        ("{{ word | upper | lower }}", "mixed"),
        ("{{ pad | len | len }}", "1"),
        ("{{user.id}}{{ user.tags.lang |strip|lower }}", "7py"),
        ("{{ none }}", "None"),
        ("{{a_1}} {{0}}", "under zero"),
        ("{{\tuser.name\n}}", "ada"),
        ("a }} b {{ n }} }}", "a }} b 12345 }}"),
        ("\\{{ x }}", "{{ x }}"),
        ("\\{{ x }} {{ user.name }}", "{{ x }} ada"),
        ("back\\slash {{word}}\\", "back\\slash MiXeD\\"),
        ("{{word}}{{word}}", "MiXeDMiXeD"),
        ("{ {{n}} }", "{ 12345 }"),
        ("x{{n}}}", "x12345}"),
    ]
    for template, want in cases:
        got = render(template, ctx)
        assert got == want, "render(%r) gave %r, expected %r" % (template, got, want)
    assert render("{{ user }}", {"user": {"k": 1}}) == str({"k": 1})

    for template in ["{{ missing }}", "{{ user.missing }}", "{{ flat.x }}", "{{ n.x }}", "{{ user.name.first }}", "{{ missing | upper }}"]:
        try:
            render(template, ctx)
        except KeyError:
            pass
        else:
            raise AssertionError("render(%r) must raise KeyError" % template)
    for template in ["{{ n", "text {{ n }} and {{ word", "{{", "{{ }}", "{{}}", "{{ n | }}", "{{ n | title }}", "{{ n || upper }}",
                     "{{ user..name }}", "{{ .n }}", "{{ n. }}", "{{ user. name }}", "{{ a b }}", "{{ n-1 }}", "{{ | upper }}", "{{ n | upper lower }}", "{{{n}}}"]:
        try:
            render(template, ctx)
        except ValueError:
            pass
        else:
            raise AssertionError("render(%r) must raise ValueError" % template)
