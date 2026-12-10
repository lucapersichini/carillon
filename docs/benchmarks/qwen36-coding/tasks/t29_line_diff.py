ID = "t29-line-diff"
TIER = 3
ENTRY = ["diff_lines"]
PROMPT = """Write a Python function `diff_lines(a: list[str], b: list[str], context: int = 3) -> list[str]` that returns a unified-style diff turning the lines `a` into the lines `b`. Do not use difflib (its matching differs from these rules).

1. Edit script. Let L(i, j) be the length of the longest common subsequence of a[i:] and b[j:]. Start with i = j = 0 and repeat until both lists are used up: if i < len(a), j < len(b) and a[i] == b[j], the line is common (i and j advance); otherwise, if j == len(b) or (i < len(a) and L(i+1, j) >= L(i, j+1)), a[i] is deleted (i advances); otherwise b[j] is inserted (j advances).

2. Hunks. Every deleted or inserted line is a change. A hunk holds a maximal group of changes in which consecutive changes are separated by at most 2*context common lines (all those common lines belong to the hunk), plus up to `context` common lines before its first change and up to `context` after its last change (fewer at the start or end of the script).

3. Output, hunk after hunk: a header "@@ -S1,N1 +S2,N2 @@", then the hunk's lines in edit-script order, each written as " " + line (common), "-" + line (deleted) or "+" + line (inserted). N1 counts the hunk's common and deleted lines, N2 its common and inserted lines. S1 is the 1-based number, in a, of the hunk's first line from a; if N1 is 0, S1 is the number of lines of a before the hunk. S2 is the same for b. Both numbers are always written, even when a count is 0 or 1.

Return [] if there are no changes. context < 0 raises ValueError.

Examples:
diff_lines(["a", "b", "c", "d"], ["a", "c", "d", "e"], 1) == ["@@ -1,4 +1,4 @@", " a", "-b", " c", " d", "+e"]
diff_lines(["a", "c"], ["a", "b", "c"], 0) == ["@@ -1,0 +2,1 @@", "+b"]"""

REFERENCE = '''
def diff_lines(a, b, context=3):
    if context < 0:
        raise ValueError("context must be >= 0")
    n, m = len(a), len(b)
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            L[i][j] = L[i + 1][j + 1] + 1 if a[i] == b[j] else max(L[i + 1][j], L[i][j + 1])
    script = []  # (op, line, lines of a before, lines of b before)
    i = j = 0
    while i < n or j < m:
        if i < n and j < m and a[i] == b[j]:
            script.append((" ", a[i], i, j))
            i += 1
            j += 1
        elif j == m or (i < n and L[i + 1][j] >= L[i][j + 1]):
            script.append(("-", a[i], i, j))
            i += 1
        else:
            script.append(("+", b[j], i, j))
            j += 1
    changes = [k for k, step in enumerate(script) if step[0] != " "]
    if not changes:
        return []
    groups = []
    first = prev = changes[0]
    for k in changes[1:]:
        if k - prev - 1 > 2 * context:
            groups.append((first, prev))
            first = k
        prev = k
    groups.append((first, prev))
    out = []
    for first, last in groups:
        part = script[max(0, first - context): min(len(script), last + context + 1)]
        n1 = sum(1 for step in part if step[0] != "+")
        n2 = sum(1 for step in part if step[0] != "-")
        a_before, b_before = part[0][2], part[0][3]
        out.append("@@ -%d,%d +%d,%d @@" % (a_before + 1 if n1 else a_before, n1, b_before + 1 if n2 else b_before, n2))
        out.extend(op + line for op, line, _, _ in part)
    return out
'''

MUTANTS = [
    # ties prefer the insertion
    REFERENCE.replace("L[i + 1][j] >= L[i][j + 1]", "L[i + 1][j] > L[i][j + 1]"),
    # hunks merged only when at most `context` common lines apart
    REFERENCE.replace("if k - prev - 1 > 2 * context:", "if k - prev - 1 > context:"),
    # a side with no lines still starts at the next line number
    REFERENCE.replace("a_before + 1 if n1 else a_before, n1, b_before + 1 if n2 else b_before, n2", "a_before + 1, n1, b_before + 1, n2"),
    # GNU style: a count of 1 is left out
    REFERENCE.replace('''        out.append("@@ -%d,%d +%d,%d @@" % (a_before + 1 if n1 else a_before, n1, b_before + 1 if n2 else b_before, n2))''', '''        s1 = a_before + 1 if n1 else a_before
        s2 = b_before + 1 if n2 else b_before
        left = "%d" % s1 if n1 == 1 else "%d,%d" % (s1, n1)
        right = "%d" % s2 if n2 == 1 else "%d,%d" % (s2, n2)
        out.append("@@ -%s +%s @@" % (left, right))'''),
    # no common subsequence: a differing line is always deleted first
    REFERENCE.replace("elif j == m or (i < n and L[i + 1][j] >= L[i][j + 1]):", "elif i < n:"),
    # negative context accepted
    REFERENCE.replace('''    if context < 0:
        raise ValueError("context must be >= 0")''', '''    context = max(context, 0)'''),
    # no context after the last change of a hunk
    REFERENCE.replace("min(len(script), last + context + 1)", "last + 1"),
]


def check(ns):
    import functools
    import random
    diff_lines = ns["diff_lines"]

    def expected(a, b, context):  # the stated rules, written another way
        @functools.lru_cache(maxsize=None)
        def lcs(i, j):
            if i == len(a) or j == len(b):
                return 0
            if a[i] == b[j]:
                return 1 + lcs(i + 1, j + 1)
            return max(lcs(i + 1, j), lcs(i, j + 1))

        script, i, j = [], 0, 0
        while i < len(a) or j < len(b):
            if i < len(a) and j < len(b) and a[i] == b[j]:
                script.append((" ", a[i], i, j)); i += 1; j += 1
            elif j == len(b) or (i < len(a) and lcs(i + 1, j) >= lcs(i, j + 1)):
                script.append(("-", a[i], i, j)); i += 1
            else:
                script.append(("+", b[j], i, j)); j += 1
        changes = [k for k, s in enumerate(script) if s[0] != " "]
        keep = [any(abs(k - c) <= context for c in changes) for k in range(len(script))]
        out, k = [], 0
        while k < len(script):
            if not keep[k]:
                k += 1
                continue
            end = k
            while end < len(script) and keep[end]:
                end += 1
            part = script[k:end]
            n1 = len([s for s in part if s[0] in " -"])
            n2 = len([s for s in part if s[0] in " +"])
            out.append("@@ -%d,%d +%d,%d @@" % (part[0][2] + (n1 > 0), n1, part[0][3] + (n2 > 0), n2))
            out += [s[0] + s[1] for s in part]
            k = end
        return out, len(a) - lcs(0, 0), len(b) - lcs(0, 0)

    def apply(a, lines):  # applies the hunks back to a
        out, pos, k = [], 0, 0
        while k < len(lines):
            head = lines[k]
            assert head.startswith("@@ -") and head.endswith(" @@"), head
            left, right = head[4:-3].split(" +")
            s1, n1 = map(int, left.split(","))
            start = s1 - 1 if n1 else s1
            assert start >= pos, "hunks overlap or go backwards"
            out += a[pos:start]
            pos = start
            k += 1
            while k < len(lines) and not lines[k].startswith("@@ "):
                op, text = lines[k][0], lines[k][1:]
                if op in " -":
                    assert a[pos] == text, "context or deleted line does not match"
                    pos += 1
                if op in " +":
                    out.append(text)
                k += 1
        return out + a[pos:]

    assert diff_lines(["a", "b", "c", "d"], ["a", "c", "d", "e"], 1) == ["@@ -1,4 +1,4 @@", " a", "-b", " c", " d", "+e"]
    assert diff_lines(["a", "c"], ["a", "b", "c"], 0) == ["@@ -1,0 +2,1 @@", "+b"]
    assert diff_lines([], []) == []
    assert diff_lines(["x", "y"], ["x", "y"]) == []
    assert diff_lines([], ["x", "y"]) == ["@@ -0,0 +1,2 @@", "+x", "+y"]
    assert diff_lines(["x", "y"], []) == ["@@ -1,2 +0,0 @@", "-x", "-y"]
    assert diff_lines(["x"], ["y"]) == ["@@ -1,1 +1,1 @@", "-x", "+y"]
    assert diff_lines(["a", "b"], ["b", "a"]) == ["@@ -1,2 +1,2 @@", "-a", " b", "+a"]
    a = list("abcdefgh")
    b = list("aBcdefGh")
    assert diff_lines(a, b, 1) == ["@@ -1,3 +1,3 @@", " a", "-b", "+B", " c", "@@ -6,3 +6,3 @@", " f", "-g", "+G", " h"]
    assert diff_lines(a, b, 2) == ["@@ -1,8 +1,8 @@", " a", "-b", "+B", " c", " d", " e", " f", "-g", "+G", " h"]
    assert diff_lines(a, b, 0) == ["@@ -2,1 +2,1 @@", "-b", "+B", "@@ -7,1 +7,1 @@", "-g", "+G"]
    long_a = ["l%d" % k for k in range(20)]
    long_b = long_a[:10] + ["new"] + long_a[10:]
    assert diff_lines(long_a, long_b) == ["@@ -8,6 +8,7 @@", " l7", " l8", " l9", "+new", " l10", " l11", " l12"], "default context 3"
    assert diff_lines(["a", "b", "c"], ["a", "c"], 0) == ["@@ -2,1 +1,0 @@", "-b"]
    assert diff_lines(["p", "q"], ["q"], 5) == ["@@ -1,2 +1,1 @@", "-p", " q"]
    for bad in (-1, -3):
        try:
            diff_lines(["a"], ["b"], bad)
        except ValueError:
            pass
        else:
            raise AssertionError("context %d must raise ValueError" % bad)

    rng = random.Random(29)
    for _ in range(250):
        alphabet = rng.choice(["ab", "abc", "abcdef"])
        a = [rng.choice(alphabet) for _ in range(rng.randint(0, 14))]
        if rng.random() < 0.5:
            b = list(a)
            for _ in range(rng.randint(0, 3)):
                k = rng.randint(0, len(b))
                if rng.random() < 0.5 and k < len(b):
                    del b[k]
                else:
                    b.insert(k, rng.choice(alphabet + "xy"))
        else:
            b = [rng.choice(alphabet) for _ in range(rng.randint(0, 14))]
        context = rng.randint(0, 3)
        got = diff_lines(a, b, context)
        want, deleted, inserted = expected(a, b, context)
        assert got == want, (a, b, context, got, want)
        assert apply(a, got) == b
        assert sum(1 for line in got if line[0] == "-" and not line.startswith("@@")) == deleted
        assert sum(1 for line in got if line[0] == "+") == inserted
    big_a = ["line %d" % (k % 37) for k in range(220)]
    big_b = [line for k, line in enumerate(big_a) if k % 11] + ["tail"]
    got = diff_lines(big_a, big_b, 2)
    assert got == expected(big_a, big_b, 2)[0] and apply(big_a, got) == big_b
