ID = "t26-ledger"
TIER = 3
ENTRY = ["Ledger", "InsufficientFunds"]
PROMPT = """Write a Python exception class `InsufficientFunds(Exception)` and a class `Ledger` that keeps integer account balances with overdraft limits and nested transactions.

Methods of `Ledger()` (it starts with no accounts; amounts and limits are ints):
- `open(account: str, overdraft: int = 0) -> None`: a new account with balance 0 and overdraft limit `overdraft`.
- `deposit(account: str, amount: int) -> None`
- `withdraw(account: str, amount: int) -> None`
- `transfer(src: str, dst: str, amount: int) -> None`: moves amount from src to dst.
- `set_overdraft(account: str, limit: int) -> None`
- `balance(account: str) -> int`
- `history(account: str) -> list[int]`: the balance changes applied to the account, oldest first: +amount for a deposit or an incoming transfer, -amount for a withdrawal or an outgoing transfer. Returns a new list each time.
- `begin() -> None`, `commit() -> None`, `rollback() -> None`: transactions (below).

Rules:
- A balance may never go below -limit, where limit is the account's overdraft limit (exactly -limit is allowed). A withdraw or transfer that would break this raises InsufficientFunds; set_overdraft raises InsufficientFunds if the current balance is already below -limit.
- Errors, checked in this order (the first failing check raises): an unknown account -> KeyError; open() of an existing account, amount <= 0, a negative overdraft or limit, or transfer with src == dst -> ValueError; then InsufficientFunds.
- A call that raises changes nothing at all (a failed transfer moves nothing and adds no history).
- begin() starts a transaction; transactions may be nested. rollback() undoes every change made since the matching begin() (balances, histories, opened accounts, overdraft limits) and ends that transaction. commit() ends the innermost transaction keeping its changes; if it is nested, its changes become part of the enclosing transaction, so a later rollback of the enclosing one undoes them too. commit() or rollback() with no open transaction raises RuntimeError.

Example: open("a"); deposit("a", 10); begin(); withdraw("a", 4); rollback() leaves balance("a") == 10 and history("a") == [10]."""

REFERENCE = '''
import copy


class InsufficientFunds(Exception):
    pass


class Ledger:
    def __init__(self):
        self._balances = {}
        self._limits = {}
        self._history = {}
        self._saved = []

    def _need(self, *accounts):
        for account in accounts:
            if account not in self._balances:
                raise KeyError(account)

    @staticmethod
    def _positive(amount):
        if amount <= 0:
            raise ValueError("amount must be positive")

    def _can_pay(self, account, amount):
        if self._balances[account] - amount < -self._limits[account]:
            raise InsufficientFunds(account)

    def open(self, account, overdraft=0):
        if account in self._balances:
            raise ValueError("account exists")
        if overdraft < 0:
            raise ValueError("negative overdraft")
        self._balances[account] = 0
        self._limits[account] = overdraft
        self._history[account] = []

    def deposit(self, account, amount):
        self._need(account)
        self._positive(amount)
        self._balances[account] += amount
        self._history[account].append(amount)

    def withdraw(self, account, amount):
        self._need(account)
        self._positive(amount)
        self._can_pay(account, amount)
        self._balances[account] -= amount
        self._history[account].append(-amount)

    def transfer(self, src, dst, amount):
        self._need(src, dst)
        if src == dst:
            raise ValueError("same account")
        self._positive(amount)
        self._can_pay(src, amount)
        self._balances[src] -= amount
        self._history[src].append(-amount)
        self._balances[dst] += amount
        self._history[dst].append(amount)

    def set_overdraft(self, account, limit):
        self._need(account)
        if limit < 0:
            raise ValueError("negative limit")
        if self._balances[account] < -limit:
            raise InsufficientFunds(account)
        self._limits[account] = limit

    def balance(self, account):
        self._need(account)
        return self._balances[account]

    def history(self, account):
        self._need(account)
        return list(self._history[account])

    def begin(self):
        self._saved.append(copy.deepcopy((self._balances, self._limits, self._history)))

    def commit(self):
        if not self._saved:
            raise RuntimeError("no transaction")
        self._saved.pop()

    def rollback(self):
        if not self._saved:
            raise RuntimeError("no transaction")
        self._balances, self._limits, self._history = self._saved.pop()
'''

MUTANTS = [
    # a nested commit is made permanent for the enclosing transaction
    REFERENCE.replace('''            raise RuntimeError("no transaction")
        self._saved.pop()''', '''            raise RuntimeError("no transaction")
        self._saved.pop()
        if self._saved:
            self._saved[-1] = copy.deepcopy((self._balances, self._limits, self._history))'''),
    # transfer withdraws before checking the destination
    REFERENCE.replace('''        self._need(src, dst)
        if src == dst:
            raise ValueError("same account")
        self._positive(amount)
        self._can_pay(src, amount)
        self._balances[src] -= amount
        self._history[src].append(-amount)''', '''        self._need(src)
        if src == dst:
            raise ValueError("same account")
        self._positive(amount)
        self._can_pay(src, amount)
        self._balances[src] -= amount
        self._history[src].append(-amount)
        self._need(dst)'''),
    # reaching exactly -limit is refused
    REFERENCE.replace("if self._balances[account] - amount < -self._limits[account]:", "if self._balances[account] - amount <= -self._limits[account]:"),
    # rollback keeps accounts opened inside the transaction
    REFERENCE.replace('''        self._balances, self._limits, self._history = self._saved.pop()''', '''        balances, limits, history = self._saved.pop()
        self._balances.update(balances)
        self._limits.update(limits)
        self._history.update(history)'''),
    # histories are not part of the transaction
    REFERENCE.replace('''        self._saved.append(copy.deepcopy((self._balances, self._limits, self._history)))''', '''        self._saved.append(copy.deepcopy((self._balances, self._limits)) + (self._history,))'''),
    # commit with no transaction is ignored
    REFERENCE.replace('''    def commit(self):
        if not self._saved:
            raise RuntimeError("no transaction")''', '''    def commit(self):
        if not self._saved:
            return'''),
    # overdraft limits are not restored by rollback
    REFERENCE.replace('''        self._balances, self._limits, self._history = self._saved.pop()''', '''        self._balances, _, self._history = self._saved.pop()'''),
    # transfer checks the funds before src == dst
    REFERENCE.replace('''        self._need(src, dst)
        if src == dst:
            raise ValueError("same account")
        self._positive(amount)
        self._can_pay(src, amount)''', '''        self._need(src, dst)
        self._positive(amount)
        self._can_pay(src, amount)
        if src == dst:
            raise ValueError("same account")'''),
]


def check(ns):
    import copy
    import random
    Ledger, InsufficientFunds = ns["Ledger"], ns["InsufficientFunds"]
    assert issubclass(InsufficientFunds, Exception)

    def raises(exc, fn, *args):
        try:
            fn(*args)
        except exc:
            return
        except Exception as e:
            raise AssertionError("%r: %s instead of %s" % (args, type(e).__name__, exc.__name__))
        raise AssertionError("%r must raise %s" % (args, exc.__name__))

    g = Ledger()
    g.open("a")
    g.deposit("a", 10)
    g.begin()
    g.withdraw("a", 4)
    assert g.balance("a") == 6
    g.rollback()
    assert g.balance("a") == 10 and g.history("a") == [10]

    g = Ledger()
    g.open("a", overdraft=5)
    g.open("b")
    assert g.balance("a") == 0 and g.history("b") == []
    g.withdraw("a", 5)
    assert g.balance("a") == -5, "exactly -limit is allowed"
    raises(InsufficientFunds, g.withdraw, "a", 1)
    raises(InsufficientFunds, g.transfer, "b", "a", 1)
    g.deposit("b", 7)
    g.transfer("b", "a", 7)
    assert g.balance("a") == 2 and g.balance("b") == 0
    assert g.history("a") == [-5, 7] and g.history("b") == [7, -7]
    raises(KeyError, g.transfer, "a", "nobody", 1)
    assert g.balance("a") == 2 and g.history("a") == [-5, 7], "transfer to an unknown account moves nothing"
    raises(InsufficientFunds, g.transfer, "a", "b", 8)
    assert g.balance("a") == 2 and g.balance("b") == 0 and g.history("b") == [7, -7], "failed transfer changes nothing"
    g.transfer("a", "b", 7)
    assert g.balance("a") == -5
    h = g.history("a")
    h.append(99)
    assert g.history("a") == [-5, 7, -7], "history returns a copy"

    raises(KeyError, g.deposit, "zz", 5)
    raises(KeyError, g.withdraw, "zz", 5)
    raises(KeyError, g.balance, "zz")
    raises(KeyError, g.history, "zz")
    raises(KeyError, g.set_overdraft, "zz", 1)
    raises(KeyError, g.transfer, "a", "zz", 1)
    raises(KeyError, g.transfer, "zz", "a", 1)
    assert g.balance("a") == -5 and g.history("a") == [-5, 7, -7], "unknown dst moves nothing"
    raises(KeyError, g.withdraw, "zz", -5)
    raises(KeyError, g.transfer, "zz", "zz", 0)
    raises(ValueError, g.open, "a")
    raises(ValueError, g.open, "c", -1)
    raises(ValueError, g.deposit, "a", 0)
    raises(ValueError, g.deposit, "a", -3)
    raises(ValueError, g.withdraw, "a", 0)
    raises(ValueError, g.withdraw, "a", -1)
    raises(ValueError, g.transfer, "a", "a", 1)
    raises(ValueError, g.transfer, "a", "a", 100)
    raises(ValueError, g.transfer, "b", "a", 0)
    raises(ValueError, g.set_overdraft, "b", -1)
    raises(InsufficientFunds, g.set_overdraft, "a", 4)
    g.set_overdraft("a", 5)
    g.set_overdraft("b", 3)
    g.withdraw("b", 10)
    assert g.balance("b") == -3
    raises(KeyError, g.balance, "c")

    raises(RuntimeError, g.commit)
    raises(RuntimeError, g.rollback)

    g = Ledger()
    g.open("a")
    g.deposit("a", 100)
    g.begin()
    g.open("b", 10)
    g.transfer("a", "b", 30)
    g.begin()
    g.withdraw("b", 40)
    g.set_overdraft("a", 50)
    g.commit()
    assert g.balance("b") == -10
    g.rollback()
    raises(KeyError, g.balance, "b")
    assert g.balance("a") == 100 and g.history("a") == [100], "outer rollback undoes the committed inner"
    raises(InsufficientFunds, g.withdraw, "a", 101)
    g.open("b")
    assert g.history("b") == []
    raises(RuntimeError, g.rollback)

    g.begin()
    g.deposit("a", 1)
    g.begin()
    g.deposit("a", 2)
    g.rollback()
    assert g.balance("a") == 101
    g.begin()
    g.deposit("a", 4)
    raises(InsufficientFunds, g.withdraw, "a", 1000)
    g.commit()
    g.commit()
    assert g.balance("a") == 105 and g.history("a") == [100, 1, 4]
    raises(RuntimeError, g.commit)

    g.begin()
    g.set_overdraft("b", 20)
    g.withdraw("b", 20)
    g.rollback()
    assert g.balance("b") == 0
    raises(InsufficientFunds, g.withdraw, "b", 1)

    rng = random.Random(26)
    for _ in range(25):
        g = Ledger()
        state = {"bal": {}, "lim": {}, "hist": {}}
        saved = []
        names = ["p", "q", "r", "s"]
        for _ in range(150):
            op = rng.choice(["open", "dep", "wd", "wd", "tr", "tr", "lim", "begin", "commit", "rollback"])
            acc, other = rng.choice(names), rng.choice(names)
            amount = rng.choice([-1, 0, 1, 5, 10, 25])
            bal, lim, hist = state["bal"], state["lim"], state["hist"]
            if op == "open":
                over = rng.choice([0, 0, 10, -1])
                if acc in bal or over < 0:
                    raises(ValueError, g.open, acc, over)
                else:
                    g.open(acc, over)
                    bal[acc], lim[acc], hist[acc] = 0, over, []
            elif op in ("dep", "wd"):
                fn = g.deposit if op == "dep" else g.withdraw
                if acc not in bal:
                    raises(KeyError, fn, acc, amount)
                elif amount <= 0:
                    raises(ValueError, fn, acc, amount)
                elif op == "wd" and bal[acc] - amount < -lim[acc]:
                    raises(InsufficientFunds, fn, acc, amount)
                else:
                    fn(acc, amount)
                    sign = 1 if op == "dep" else -1
                    bal[acc] += sign * amount
                    hist[acc].append(sign * amount)
            elif op == "tr":
                if acc not in bal or other not in bal:
                    raises(KeyError, g.transfer, acc, other, amount)
                elif acc == other or amount <= 0:
                    raises(ValueError, g.transfer, acc, other, amount)
                elif bal[acc] - amount < -lim[acc]:
                    raises(InsufficientFunds, g.transfer, acc, other, amount)
                else:
                    g.transfer(acc, other, amount)
                    bal[acc] -= amount
                    bal[other] += amount
                    hist[acc].append(-amount)
                    hist[other].append(amount)
            elif op == "lim":
                limit = rng.choice([0, 5, 20, -2])
                if acc not in bal:
                    raises(KeyError, g.set_overdraft, acc, limit)
                elif limit < 0:
                    raises(ValueError, g.set_overdraft, acc, limit)
                elif bal[acc] < -limit:
                    raises(InsufficientFunds, g.set_overdraft, acc, limit)
                else:
                    g.set_overdraft(acc, limit)
                    lim[acc] = limit
            elif op == "begin":
                g.begin()
                saved.append(copy.deepcopy(state))
            elif op == "commit":
                if saved:
                    g.commit()
                    saved.pop()
                else:
                    raises(RuntimeError, g.commit)
            else:
                if saved:
                    g.rollback()
                    state = saved.pop()
                else:
                    raises(RuntimeError, g.rollback)
            for name in names:
                if name in state["bal"]:
                    assert g.balance(name) == state["bal"][name], (op, name)
                    assert g.history(name) == state["hist"][name], (op, name)
                else:
                    raises(KeyError, g.balance, name)
