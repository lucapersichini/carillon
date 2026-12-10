```python
class Inventory:
    """Stock of one warehouse: units on hand per item, and units reserved for open orders.

    Inventory() starts empty; Inventory(stock) starts from a copy of the dict `stock`
    (item -> units). The caller's dict is never changed and two inventories never share state.
    """

    def __init__(self, stock=None):
        if stock is None:
            self.stock = {}
        else:
            self.stock = dict(stock)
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
        if self.available(item) >= units:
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
```