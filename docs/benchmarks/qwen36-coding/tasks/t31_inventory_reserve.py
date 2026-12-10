ID = "t31-inventory-reserve"
TIER = 4
ENTRY = ["Inventory"]

BUGGY = '''
class Inventory:
    """Stock of one warehouse: units on hand per item, and units reserved for open orders.

    Inventory() starts empty; Inventory(stock) starts from a copy of the dict `stock`
    (item -> units). The caller's dict is never changed and two inventories never share state.
    """

    def __init__(self, stock={}):
        self.stock = stock
        self.reserved = {}

    def add(self, item, units):
        """Adds `units` units of `item` to the stock; ValueError if units <= 0."""
        if units <= 0:
            raise ValueError("units must be positive")
        self.stock[item] = self.stock.get(item, 0) + units

    def available(self, item):
        """Units of `item` on hand and not reserved (0 for an item never seen)."""
        return self.stock.get(item, 0) - self.reserved.get(item, 0)

    def reserve(self, item, units):
        """Reserves `units` units of `item` for an order: returns True and records the
        reservation if at least that many units are available, otherwise returns False and
        changes nothing. ValueError if units <= 0."""
        if units <= 0:
            raise ValueError("units must be positive")
        if self.available(item) > units:
            self.reserved[item] = self.reserved.get(item, 0) + units
            return True
        return False

    def release(self, item, units):
        """Cancels `units` units of the reservations of `item`; they become available again.
        ValueError if more units are released than are reserved."""
        held = self.reserved.get(item, 0)
        if units > held:
            raise ValueError("only %d reserved" % held)
        if units == held:
            del self.reserved[item]
        else:
            self.reserved[item] = held - units

    def ship(self, item, units):
        """Ships `units` reserved units of `item`: they leave the reservations and the stock.
        ValueError if more units are shipped than are reserved."""
        self.release(item, units)
        self.stock[item] -= units
        if self.stock[item] == 0:
            del self.stock[item]

    def report(self):
        """Sorted list of (item, on_hand, reserved) for every item with units on hand."""
        return [(item, self.stock[item], self.reserved.get(item, 0)) for item in sorted(self.stock)]
'''

REPORT = ("Our two warehouse objects, both created empty, show each other's stock: after adding bolts to one, "
          "the bolts appear in the other too. Also, an order for the last 8 units of an item is refused "
          "although exactly 8 are available.")

PROMPT = ("This Python module has a bug report against it.\n\n```python\n" + BUGGY.strip("\n") + "\n```\n\n"
          "Report from a user: " + REPORT + "\n\n"
          "Find and fix the bug(s). Reply with the complete corrected module in one Python code block, "
          "keeping every name and signature.")


def _edit(source, *changes):
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


SHARED = ("def __init__(self, stock={}):\n        self.stock = stock\n",
          "def __init__(self, stock=None):\n        self.stock = dict(stock) if stock else {}\n")
BOUNDARY = ("if self.available(item) > units:", "if self.available(item) >= units:")

REFERENCE = _edit(BUGGY, SHARED, BOUNDARY)

MUTANTS = [
    BUGGY,
    # only the boundary fixed: empty inventories still share one dict
    _edit(BUGGY, BOUNDARY),
    # only the shared dict fixed: the last units still cannot be reserved
    _edit(BUGGY, SHARED),
    # a None default, but the caller's dict is kept (and changed) instead of copied
    _edit(BUGGY, ("def __init__(self, stock={}):\n        self.stock = stock\n",
                  "def __init__(self, stock=None):\n        self.stock = stock if stock is not None else {}\n"), BOUNDARY),
]


def check(ns):
    Inventory = ns["Inventory"]
    a, b = Inventory(), Inventory()
    a.add("bolt", 10)
    assert a.available("bolt") == 10
    assert b.available("bolt") == 0, "two empty inventories share their stock"
    assert Inventory().report() == [], "a new inventory is not empty"
    base = {"nut": 5}
    w = Inventory(base)
    w.add("nut", 3)
    w.add("gear", 2)
    assert base == {"nut": 5}, "the caller's dict was changed"
    assert Inventory(base).report() == [("nut", 5, 0)]
    assert w.report() == [("gear", 2, 0), ("nut", 8, 0)]
    assert w.reserve("nut", 8) is True, "reserving exactly the available units must succeed"
    assert w.available("nut") == 0
    assert w.reserve("nut", 1) is False
    assert w.reserve("gear", 3) is False and w.available("gear") == 2
    assert w.reserve("gear", 1) is True and w.available("gear") == 1
    assert w.reserve("washer", 1) is False and w.available("washer") == 0
    assert w.report() == [("gear", 2, 1), ("nut", 8, 8)]
    w.release("nut", 3)
    assert w.available("nut") == 3
    w.ship("nut", 5)
    assert w.report() == [("gear", 2, 1), ("nut", 3, 0)]
    assert w.reserve("nut", 3) is True
    w.ship("nut", 3)
    assert w.available("nut") == 0 and w.report() == [("gear", 2, 1)]
    bad_calls = [lambda: w.add("x", 0), lambda: w.add("x", -2), lambda: w.reserve("gear", 0),
                 lambda: w.release("gear", 2), lambda: w.ship("gear", 5), lambda: w.release("nut", 1)]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("ValueError expected")
    assert w.report() == [("gear", 2, 1)], "a refused call changed the state"
    c = Inventory({"pin": 4})
    assert c.reserve("pin", 4) is True and c.reserve("pin", 1) is False
    assert a.available("bolt") == 10 and b.report() == []
