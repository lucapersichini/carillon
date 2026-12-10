"""The tasks of the CODING QUALITY check of Nemotron 3 Nano on the ring (2026-11-26): 16 small programming tasks graded by running the answer against tests, and 4 first moves of a coding agent graded by the tool call the model
makes. Written for this check; not taken from a benchmark. Data only: `make_scenarios.py` turns them into prompts, `grade.py` reads the answers."""

ASK = ' Answer with one Python code block that defines it, using only the standard library.'

# (name, the request, the tests: Python statements that run after the answer's code)
CODING = [
    ('palindrome', 'Write a Python function `is_palindrome(text)` that returns True when the letters and digits of `text`, ignoring case and every other character, read the same backwards.',
     '''assert is_palindrome("A man, a plan, a canal: Panama")
assert not is_palindrome("hello")
assert is_palindrome("")
assert is_palindrome(".,")
assert is_palindrome("No 'x' in Nixon")
assert not is_palindrome("ab1ba2")'''),
    ('intervals', 'Write a Python function `merge_intervals(intervals)` that takes a list of [start, end] pairs in any order and returns the merged, non-overlapping intervals sorted by start. Intervals that only touch (end equal to the next start) are merged. Do not modify the input.',
     '''assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[5,6],[1,2]]) == [[1,2],[5,6]]
assert merge_intervals([]) == []
assert merge_intervals([[1,10],[2,3]]) == [[1,10]]
data = [[3,4],[1,2]]
merge_intervals(data)
assert data == [[3,4],[1,2]]'''),
    ('toroman', 'Write a Python function `to_roman(number)` that converts an integer from 1 to 3999 to a Roman numeral string, and raises ValueError for any other integer.',
     '''for n, r in [(1,"I"),(4,"IV"),(9,"IX"),(14,"XIV"),(40,"XL"),(90,"XC"),(400,"CD"),(1994,"MCMXCIV"),(2024,"MMXXIV"),(3999,"MMMCMXCIX")]:
    assert to_roman(n) == r, (n, to_roman(n))
for bad in (0, 4000, -1):
    try:
        to_roman(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)'''),
    ('lru', 'Write a Python class `LRUCache` with `LRUCache(capacity)`, `get(key)` returning the value or -1, and `put(key, value)`; when a put makes the cache exceed its capacity the least recently used key is removed. Both get and put count as a use. Both must run in constant time.',
     '''c = LRUCache(2)
c.put(1, 1); c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(4, 4)
assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
c.put(3, 30); c.put(5, 5)
assert c.get(4) == -1 and c.get(3) == 30 and c.get(5) == 5'''),
    ('topwords', 'Write a Python function `top_words(text, k)` that returns the k most frequent words of `text` as a list, case-insensitive (return them in lower case), a word being a maximal run of the letters a to z. Order by frequency, highest first, then alphabetically.',
     '''assert top_words("the cat the dog The end, a cat!", 2) == ["the", "cat"]
assert top_words("b a b a c", 3) == ["a", "b", "c"]
assert top_words("", 3) == []
assert top_words("x1y x", 5) == ["x", "y"]
assert top_words("Zed zed ant", 1) == ["zed"]'''),
    ('duration', 'Write a Python function `parse_duration(text)` that converts strings such as "1h30m15s", "45m", "2h5s" or "90s" into a number of seconds. The units are h, m, s, each at most once and in that order. Raise ValueError for anything else, including an empty string.',
     '''assert parse_duration("1h30m15s") == 5415
assert parse_duration("45m") == 2700
assert parse_duration("2h5s") == 7205
assert parse_duration("90s") == 90
assert parse_duration("0h") == 0
for bad in ("", "5", "1m1h", "1h1h", "h", "1h 30m", "-5s", "1.5h", "10x"):
    try:
        parse_duration(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(repr(bad))'''),
    ('spiral', 'Write a Python function `spiral(matrix)` that returns the elements of a rectangular list of lists in clockwise spiral order, starting at the top-left corner.',
     '''assert spiral([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]
assert spiral([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]
assert spiral([[1],[2],[3]]) == [1,2,3]
assert spiral([[1,2,3]]) == [1,2,3]
assert spiral([]) == []
assert spiral([[1,2],[3,4],[5,6]]) == [1,2,4,6,5,3]'''),
    ('unique', 'Write a Python function `longest_unique(s)` that returns the longest substring of `s` with no repeated character; if several have that length, return the first one.',
     '''assert longest_unique("abcabcbb") == "abc"
assert longest_unique("bbbbb") == "b"
assert longest_unique("pwwkew") == "wke"
assert longest_unique("") == ""
assert longest_unique("dvdf") == "vdf"
assert longest_unique("abba") == "ab"'''),
    ('rpn', 'Write a Python function `eval_rpn(tokens)` that evaluates a reverse Polish expression given as a list of strings with integers and the operators + - * /. Division of integers truncates toward zero. Raise ValueError for a malformed expression.',
     '''assert eval_rpn(["2","1","+","3","*"]) == 9
assert eval_rpn(["4","13","5","/","+"]) == 6
assert eval_rpn(["10","6","9","3","+","-11","*","/","*","17","+","5","+"]) == 22
assert eval_rpn(["-7","2","/"]) == -3
assert eval_rpn(["7","-2","/"]) == -3
assert eval_rpn(["100000000000000000001","1","/"]) == 100000000000000000001
for bad in ([], ["1","2"], ["+"], ["1","+"]):
    try:
        eval_rpn(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)'''),
    ('rle', 'Write two Python functions, `encode(s)` and `decode(pairs)`: `encode` turns a string into a list of (character, count) tuples for its runs of equal characters, `decode` turns such a list back into the string.',
     '''assert encode("aaabccd") == [("a",3),("b",1),("c",2),("d",1)]
assert encode("") == []
assert decode([("x",4),("y",1)]) == "xxxxy"
for s in ("", "a", "111222", "abcabc", "  \\n\\n"):
    assert decode(encode(s)) == s'''),
    ('toposort', 'Write a Python function `topo_order(n, edges)` for the nodes 0..n-1 and directed edges (a, b) meaning a must come before b. Return the topological order that is lexicographically smallest, or None if the graph has a cycle.',
     '''assert topo_order(4, [(1,0),(2,0),(3,1),(3,2)]) == [3,1,2,0]
assert topo_order(3, []) == [0,1,2]
assert topo_order(2, [(0,1),(1,0)]) is None
assert topo_order(1, [(0,0)]) is None
assert topo_order(5, [(4,0),(3,2)]) == [1,3,2,4,0]
assert topo_order(3, [(2,1),(2,1)]) == [0,2,1]'''),
    ('dijkstra', 'Write a Python function `shortest(n, edges, source)` for the nodes 0..n-1 and directed edges (a, b, weight) with non-negative weights. Return a list with the length of the shortest path from `source` to every node, and None for a node that cannot be reached.',
     '''assert shortest(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0) == [0,3,1,4]
assert shortest(3, [(0,1,2)], 0) == [0,2,None]
assert shortest(1, [], 0) == [0]
assert shortest(3, [(1,0,1)], 0) == [0,None,None]
assert shortest(2, [(0,1,5),(0,1,3)], 0) == [0,3]
assert shortest(3, [(0,1,0),(1,2,0)], 0) == [0,0,0]'''),
    ('wrap', 'Write a Python function `wrap(text, width)` that splits `text` into words on whitespace and returns a list of lines, each as long as possible but at most `width` characters, words separated by one space. A word longer than `width` is cut into pieces of `width` characters, each on its own line, except that the last piece may be followed by further words if they fit.',
     '''assert wrap("the quick brown fox", 10) == ["the quick", "brown fox"]
assert wrap("a b c", 1) == ["a", "b", "c"]
assert wrap("", 5) == []
assert wrap("abcdefghij", 4) == ["abcd", "efgh", "ij"]
assert wrap("abcdefg hi", 5) == ["abcde", "fg hi"]
assert wrap("  one   two  ", 7) == ["one two"]'''),
    ('flatten', 'Write a Python function `flatten(value)` that flattens nested dictionaries and lists into one dictionary whose keys are dotted paths, list positions being numbers: {"a": {"b": [1, {"c": 2}]}} becomes {"a.b.0": 1, "a.b.1.c": 2}. An empty dictionary or list inside the structure is kept as the value of its path. The argument is a dictionary.',
     '''assert flatten({"a": {"b": [1, {"c": 2}]}}) == {"a.b.0": 1, "a.b.1.c": 2}
assert flatten({}) == {}
assert flatten({"a": {}, "b": []}) == {"a": {}, "b": []}
assert flatten({"x": 1, "y": {"z": None}}) == {"x": 1, "y.z": None}
assert flatten({"l": [[1,2],[3]]}) == {"l.0.0": 1, "l.0.1": 2, "l.1.0": 3}'''),
    ('calculator', 'Write a Python function `calculate(expression)` that evaluates an arithmetic expression with non-negative integers, + - * /, parentheses, spaces and unary minus, with the usual precedence; / is integer division truncating toward zero. Do not use eval, exec or ast.',
     '''assert calculate("1 + 2 * 3") == 7
assert calculate("(1 + 2) * 3") == 9
assert calculate("10 - 4 - 3") == 3
assert calculate("100 / 7 / 2") == 7
assert calculate("-3 + 5") == 2
assert calculate("-(2 + 3) * 2") == -10
assert calculate("7 / -2") == -3
assert calculate("2 * (3 + 4 * (5 - 2))") == 30
assert calculate(" 42 ") == 42'''),
    ('bugfix', '''This binary search has bugs: it should return the index of the first element of the sorted list `a` that is greater than or equal to `x`, or len(a) if there is none.

```python
def lower_bound(a, x):
    lo, hi = 0, len(a) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo
```

Write the corrected function `lower_bound(a, x)`.''',
     '''import bisect, random
assert lower_bound([], 5) == 0
assert lower_bound([1,3,5], 6) == 3
assert lower_bound([1,3,3,5], 3) == 1
assert lower_bound([2], 1) == 0
r = random.Random(7)
for _ in range(500):
    a = sorted(r.randrange(20) for _ in range(r.randrange(0, 12)))
    x = r.randrange(-2, 23)
    assert lower_bound(a, x) == bisect.bisect_left(a, x), (a, x)'''),
]

SYSTEM = 'You are a coding agent working in a software repository on the user\'s computer. Use the tools to look at the code and act; do not guess what a file contains.'


def tool(name, description, **parameters):
    return dict(name=name, description=description, parameters=dict(type='object', properties={k: dict(type='string', description=v) for k, v in parameters.items()}, required=list(parameters)))


TOOLS = [
    tool('list_dir', 'List the files of a directory.', path='The directory, relative to the repository.'),
    tool('read_file', 'Read a file.', path='The file, relative to the repository.'),
    tool('search', 'Search the files for a regular expression and return the matching lines.', pattern='The regular expression.', path='The directory or file to search.'),
    tool('edit_file', 'Replace a piece of text of a file with another.', path='The file.', old_text='The exact text to replace.', new_text='The new text.'),
    tool('run_command', 'Run a shell command in the repository and return its output.', command='The command.'),
]

# (name, the request, the tools that are a right first move, a regular expression the call's parameters must match somewhere)
AGENT = [
    ('agent-read', 'What does the function load_config in src/config.py return when the configuration file is missing?', ('read_file', 'search'), r'config\.py|load_config'),
    ('agent-tests', 'Run the unit tests (we use pytest) and tell me which ones fail.', ('run_command',), r'pytest'),
    ('agent-rename', 'Rename the function fetch_all to fetch_every in utils.py and wherever it is used.', ('search', 'read_file'), r'fetch_all|utils\.py'),
    ('agent-find', 'Where is the constant MAX_RETRIES defined in this project?', ('search',), r'MAX_RETRIES'),
]
