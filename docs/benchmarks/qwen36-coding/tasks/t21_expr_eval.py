ID = "t21-expr-eval"
TIER = 3
ENTRY = ["evaluate"]
PROMPT = """Write a Python function `evaluate(expr: str, variables: dict | None = None) -> int | float` that evaluates an arithmetic expression. Do not use eval, exec or compile.

Tokens (spaces between tokens are ignored):
- numbers: one or more digits, optionally followed by "." and one or more digits. "12" is the int 12, "1.5" the float 1.5; "1." and ".5" are malformed.
- names: a letter or "_" followed by letters, digits or "_"; a name's value is variables[name] (an int or float). variables=None means no variables.
- operators: + - * / % ** and parentheses. "**" is two adjacent asterisks.

Precedence, from lowest to highest:
1. binary + and -, left associative;
2. * / %, left associative;
3. unary - and unary + (prefix, may repeat: "--3" is 3, "2*-3" is -6);
4. ** (power), right associative; its right operand may itself start with unary signs.
So "-2 ** 2" is -4, "2 ** 3 ** 2" is 512, "2 ** -1" is 0.5, "2 ** -3 ** 2" is 2 ** -9.

Every operator computes exactly what the same Python operator computes on the operand values: "/" is true division and always gives a float ("6/3" is 2.0), "%" follows Python ("-7 % 3" is 2), "**" on ints gives an int when the exponent is a non-negative int. The result is that Python value (an int stays an int).

Errors:
- ValueError for a malformed expression: an empty or blank expression, an unexpected character, a malformed number, a missing operand ("1 +", "* 2", "2 // 3", "2 * * 3"), two operands in a row ("2 3", "2 (3)"), unbalanced or empty parentheses ("(1", "1)", "()").
- NameError for a name that is not in variables.
- ZeroDivisionError for "/" or "%" by zero, and for 0 raised to a negative power."""

REFERENCE = '''
DIGITS = "0123456789"
LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_"


def _tokens(expr):
    out = []
    i, n = 0, len(expr)
    while i < n:
        c = expr[i]
        if c.isspace():
            i += 1
        elif c in DIGITS:
            j = i
            while j < n and expr[j] in DIGITS:
                j += 1
            if j < n and expr[j] == ".":
                k = j + 1
                while k < n and expr[k] in DIGITS:
                    k += 1
                if k == j + 1:
                    raise ValueError("malformed number")
                out.append(("num", float(expr[i:k])))
                i = k
            else:
                out.append(("num", int(expr[i:j])))
                i = j
        elif c in LETTERS:
            j = i
            while j < n and (expr[j] in LETTERS or expr[j] in DIGITS):
                j += 1
            out.append(("name", expr[i:j]))
            i = j
        elif expr.startswith("**", i):
            out.append(("op", "**"))
            i += 2
        elif c in "+-*/%()":
            out.append(("op", c))
            i += 1
        else:
            raise ValueError("unexpected character %r" % c)
    return out


class _Parser:
    def __init__(self, tokens, variables):
        self.tokens = tokens
        self.i = 0
        self.variables = variables

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else (None, None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expr(self):
        value = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.take()[1]
            right = self.term()
            value = value + right if op == "+" else value - right
        return value

    def term(self):
        value = self.unary()
        while self.peek() in (("op", "*"), ("op", "/"), ("op", "%")):
            op = self.take()[1]
            right = self.unary()
            if op == "*":
                value = value * right
            elif op == "/":
                value = value / right
            else:
                value = value % right
        return value

    def unary(self):
        if self.peek() == ("op", "-"):
            self.take()
            return -self.unary()
        if self.peek() == ("op", "+"):
            self.take()
            return +self.unary()
        return self.power()

    def power(self):
        base = self.atom()
        if self.peek() == ("op", "**"):
            self.take()
            return base ** self.unary()
        return base

    def atom(self):
        kind, value = self.take()
        if kind == "num":
            return value
        if kind == "name":
            if value not in self.variables:
                raise NameError(value)
            return self.variables[value]
        if (kind, value) == ("op", "("):
            inner = self.expr()
            if self.take() != ("op", ")"):
                raise ValueError("missing )")
            return inner
        raise ValueError("missing operand")


def evaluate(expr, variables=None):
    parser = _Parser(_tokens(expr), variables or {})
    value = parser.expr()
    if parser.i != len(parser.tokens):
        raise ValueError("unexpected token")
    return value
'''

_BASE = REFERENCE

MUTANTS = [
    # power left associative
    _BASE.replace('''            return base ** self.unary()
        return base''', '''            value = base ** self.unary_no_power()
            while self.peek() == ("op", "**"):
                self.take()
                value = value ** self.unary_no_power()
            return value
        return base

    def unary_no_power(self):
        if self.peek() == ("op", "-"):
            self.take()
            return -self.unary_no_power()
        if self.peek() == ("op", "+"):
            self.take()
            return +self.unary_no_power()
        return self.atom()'''),
    # unary minus binds tighter than power
    _BASE.replace('''    def unary(self):
        if self.peek() == ("op", "-"):''', '''    def unary(self):
        return self.power()

    def sign(self):
        if self.peek() == ("op", "-"):''').replace('''            return -self.unary()
        if self.peek() == ("op", "+"):
            self.take()
            return +self.unary()
        return self.power()

    def power(self):
        base = self.atom()''', '''            return -self.sign()
        if self.peek() == ("op", "+"):
            self.take()
            return +self.sign()
        return self.atom()

    def power(self):
        base = self.sign()'''),
    # trailing tokens ignored
    _BASE.replace('''    if parser.i != len(parser.tokens):
        raise ValueError("unexpected token")
''', ""),
    # integer division for ints
    _BASE.replace('''                value = value / right''', '''                value = value // right if isinstance(value, int) and isinstance(right, int) else value / right'''),
    # unknown name raises KeyError
    _BASE.replace('''            if value not in self.variables:
                raise NameError(value)
''', ""),
    # C-style modulo
    _BASE.replace('''                value = value % right''', '''                import math
                value = math.fmod(value, right) if right else value % right'''),
]


def check(ns):
    import random
    evaluate = ns["evaluate"]

    def raises(exc, expr, variables=None):
        try:
            evaluate(expr, variables)
        except exc:
            return
        except Exception as e:  # a wrong exception type
            raise AssertionError("%r: %s instead of %s" % (expr, type(e).__name__, exc.__name__))
        raise AssertionError("%r must raise %s" % (expr, exc.__name__))

    def same(got, want, expr):
        assert type(got) is type(want) and got == want, (expr, got, want)

    fixed = {
        "1": 1, "12": 12, "1.5": 1.5, "  7  ": 7, "1+2*3": 7, "(1+2)*3": 9, "10-4-3": 3, "2*3*4": 24,
        "100/10/5": 2.0, "6/3": 2.0, "7/2": 3.5, "-7 % 3": 2, "7 % -3": -2, "17%5*2": 4, "2*17%5": 4,
        "-2 ** 2": -4, "(-2) ** 2": 4, "2 ** 3 ** 2": 512, "2 ** -1": 0.5, "2 ** -3 ** 2": 2 ** -9,
        "--3": 3, "-+-3": 3, "2*-3": -6, "2--3": 5, "-(2+3)": -5, "+4": 4, "2 * -3 ** 2": -18,
        "((((5))))": 5, "1 - -1": 2, "3 - 2 - 1": 0, "2 ** 10": 1024, "1.5 * 2": 3.0, "0.1 + 0.2": 0.1 + 0.2,
        "10 % 4 % 3": 2, "2*3**2": 18, "(2*3)**2": 36, "-3**2*2": -18, "8 / 2 * 4": 16.0, "1-2+3": 2,
        "4.5 % 2": 0.5, "2**0": 1, "(1+2)*(3+4)": 21, "1 + 2 * 3 - 4 / 2": 5.0,
    }
    for expr, want in fixed.items():
        same(evaluate(expr), want, expr)
    same(evaluate("x * 2 + y", {"x": 3, "y": 0.5}), 6.5, "vars")
    same(evaluate("-x ** 2", {"x": 3}), -9, "-x**2")
    same(evaluate("_a1 + B_", {"_a1": 1, "B_": 2}), 3, "names")
    same(evaluate("rate*(1+rate)", {"rate": 2}), 6, "rate")
    same(evaluate("3", None), 3, "None vars")
    for bad in ["", "   ", "1 +", "* 2", "2 // 3", "2 * * 3", "2 3", "2 (3)", "(1", "1)", "()", "(1+2))", "1.", ".5",
                "1.2.3", "2 $ 3", "1 + (2 * )", "x y", "3x", "2 ** ", "(", ")", "1 ++", "1,5", "4 = 4"]:
        raises(ValueError, bad, {"x": 1, "y": 2})
    raises(NameError, "x + 1")
    raises(NameError, "a * b", {"a": 1})
    raises(ZeroDivisionError, "1 / 0")
    raises(ZeroDivisionError, "5 % (2 - 2)")
    raises(ZeroDivisionError, "1.5 / z", {"z": 0})
    raises(ZeroDivisionError, "0 ** -1")

    rng = random.Random(21)

    def gen(depth):
        r = rng.random()
        if depth <= 0 or r < 0.25:
            choice = rng.random()
            if choice < 0.45:
                return str(rng.randint(0, 20))
            if choice < 0.6:
                return "%d.%d" % (rng.randint(0, 9), rng.choice([5, 25, 75]))
            return rng.choice(["a", "b", "c"])
        if r < 0.35:
            return rng.choice(["-", "+", "- "]) + gen(depth - 1)
        if r < 0.45:
            return "(" + gen(depth - 1) + ")"
        if r < 0.55:
            base = rng.choice([str(rng.randint(0, 6)), "a", "(" + gen(depth - 1) + ")"])
            exponent = rng.choice(["0", "1", "2", "3", "-1", "-2", "- 1"])
            return base + rng.choice([" ** ", "**"]) + exponent
        op = rng.choice(["+", "-", "*", "/", "%", "+", "-", "*"])
        return gen(depth - 1) + rng.choice([" ", ""]) + op + rng.choice([" ", ""]) + gen(depth - 1)

    variables = {"a": 3, "b": -2, "c": 0.5}
    for _ in range(400):
        expr = gen(4)
        try:
            want = eval(expr, {"__builtins__": {}}, dict(variables))
        except ZeroDivisionError:
            raises(ZeroDivisionError, expr, variables)
            continue
        if isinstance(want, complex):
            continue
        got = evaluate(expr, variables)
        assert type(got) is type(want) and got == want, (expr, got, want)
