ID = "t17-csv-escapes"
TIER = 2
ENTRY = ["parse_line"]
PROMPT = r'''Write a Python function `parse_line(line: str, sep: str = ",") -> list[str]` that splits one line of a CSV-like format into its fields. Do not use the csv module: its rules differ from these.

- Fields are separated by sep. Without quotes or escapes, a line with k separators has k + 1 fields; the empty line gives [""], and "a," gives ["a", ""].
- A backslash escapes the next character anywhere in the line, inside or outside quotes: `\x` stands for the literal character x, so `\,` is a comma that does not separate fields, `\"` is a literal quote and `\\` is one backslash. A backslash as the very last character of the line raises ValueError.
- A field is quoted when its text in the line starts with an unescaped double quote `"`. A quoted field runs to the next unescaped quote that is not part of a pair: inside it, sep is an ordinary character, and two quotes in a row `""` stand for one literal quote. After the closing quote the next character must be sep or the end of the line, otherwise ValueError. A quoted field with no closing quote raises ValueError. The surrounding quotes are not part of the field's value.
- In a field that is not quoted, a quote is an ordinary character. Spaces are always kept (so a field that starts with a space and then a quote is not quoted).
- sep must be a single character other than `"` and `\`; otherwise raise ValueError.

Examples: parse_line('a,"b,c",d') == ["a", "b,c", "d"]; parse_line('"say ""hi"""') == ['say "hi"']; parse_line(r'x\,y,z') == ["x,y", "z"]; parse_line("p;q", sep=";") == ["p", "q"].'''

REFERENCE = r'''
def parse_line(line, sep=","):
    if len(sep) != 1 or sep in '"\\':
        raise ValueError("bad separator")
    fields = []
    i, n = 0, len(line)
    while True:
        cur = []
        if i < n and line[i] == '"':
            i += 1
            while True:
                if i >= n:
                    raise ValueError("no closing quote")
                ch = line[i]
                if ch == "\\":
                    if i + 1 >= n:
                        raise ValueError("backslash at the end")
                    cur.append(line[i + 1])
                    i += 2
                elif ch == '"':
                    if i + 1 < n and line[i + 1] == '"':
                        cur.append('"')
                        i += 2
                    else:
                        i += 1
                        break
                else:
                    cur.append(ch)
                    i += 1
            if i < n and line[i] != sep:
                raise ValueError("text after the closing quote")
        else:
            while i < n and line[i] != sep:
                if line[i] == "\\":
                    if i + 1 >= n:
                        raise ValueError("backslash at the end")
                    cur.append(line[i + 1])
                    i += 2
                else:
                    cur.append(line[i])
                    i += 1
        fields.append("".join(cur))
        if i >= n:
            return fields
        i += 1
'''

MUTANTS = [
    # the csv module
    r'''
import csv


def parse_line(line, sep=","):
    if len(sep) != 1 or sep in '"\\':
        raise ValueError("bad separator")
    try:
        rows = list(csv.reader([line], delimiter=sep, quotechar='"', escapechar="\\", doublequote=True, strict=True))
    except csv.Error as e:
        raise ValueError(str(e))
    return rows[0] if rows else [""]
''',
    # no check of the text after a closing quote
    REFERENCE.replace('''            if i < n and line[i] != sep:
                raise ValueError("text after the closing quote")''', '''            while i < n and line[i] != sep:
                cur.append(line[i])
                i += 1'''),
    # backslashes only escape inside quotes
    REFERENCE.replace(r'''            while i < n and line[i] != sep:
                if line[i] == "\\":
                    if i + 1 >= n:
                        raise ValueError("backslash at the end")
                    cur.append(line[i + 1])
                    i += 2
                else:
                    cur.append(line[i])
                    i += 1''', r'''            while i < n and line[i] != sep:
                cur.append(line[i])
                i += 1'''),
    # a trailing backslash is kept instead of raising
    REFERENCE.replace(r'''                    if i + 1 >= n:
                        raise ValueError("backslash at the end")
                    cur.append(line[i + 1])
                    i += 2
                else:
                    cur.append(line[i])
                    i += 1''', r'''                    if i + 1 >= n:
                        cur.append("\\")
                        i += 1
                        continue
                    cur.append(line[i + 1])
                    i += 2
                else:
                    cur.append(line[i])
                    i += 1'''),
    # leading spaces are stripped before looking for a quote
    REFERENCE.replace('''        cur = []
        if i < n and line[i] == '"':''', '''        cur = []
        while i < n and line[i] == " ":
            i += 1
        if i < n and line[i] == '"':'''),
]


def check(ns):
    parse = ns["parse_line"]

    cases = [
        (('a,"b,c",d',), ["a", "b,c", "d"]),
        (('"say ""hi"""',), ['say "hi"']),
        ((r"x\,y,z",), ["x,y", "z"]),
        (("p;q",), ["p;q"]),
        (("p;q", ";"), ["p", "q"]),
        (("",), [""]),
        (("a,",), ["a", ""]),
        ((",",), ["", ""]),
        ((",,a,,",), ["", "", "a", "", ""]),
        (("abc",), ["abc"]),
        ((" a , b ",), [" a ", " b "]),
        (('""',), [""]),
        (('"",""',), ["", ""]),
        (('a,""',), ["a", ""]),
        (('"a,b"',), ["a,b"]),
        (('"a""b",c',), ['a"b', "c"]),
        (('"""",x',), ['"', "x"]),
        (('ab"c,d"',), ['ab"c', 'd"']),
        ((' "a",b',), [' "a"', "b"]),
        ((r'\"a",b',), ['"a"', "b"]),
        ((r'"a\"b",c',), ['a"b', "c"]),
        ((r'"a\\",c',), ["a\\", "c"]),
        ((r"a\\,b",), ["a\\", "b"]),
        ((r"a\\\,b",), ["a\\,b"]),
        ((r"\a\b",), ["ab"]),
        ((r'"x\,y"',), ["x,y"]),
        (("a\tb,c\td", "\t"), ["a", "b,c", "d"]),
        (('"a\tb"\tc', "\t"), ["a\tb", "c"]),
        (('"one;two";3', ";"), ["one;two", "3"]),
        (('"line, with ""quotes"" and \\, escapes",end',), ['line, with "quotes" and , escapes', "end"]),
        (("é,ü",), ["é", "ü"]),
    ]
    for args, want in cases:
        got = parse(*args)
        assert got == want, "parse_line%r gave %r, expected %r" % (args, got, want)
    assert parse(line="1|2", sep="|") == ["1", "2"]

    bad = [
        ('"abc',), ('"abc,def',), ('"a""',), ('a,"b',), ('"a"b',), ('"a" ,b',), ('x,"y"z,w',),
        ("abc\\",), ('"abc\\',), ("a,\\",), ('"a"\\',),
        ("a,b", ""), ("a,b", ",,"), ("a,b", '"'), ("a,b", "\\"),
    ]
    for args in bad:
        try:
            parse(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("parse_line%r must raise ValueError" % (args,))
