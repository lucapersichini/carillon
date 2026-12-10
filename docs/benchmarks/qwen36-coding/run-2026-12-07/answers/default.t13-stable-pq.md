```python
import heapq
import time


class StablePQ:
    """A min-priority queue of distinct items whose priorities can be changed, with stable ties."""

    def __init__(self):
        # We use a heap to maintain the priority queue order.
        # Each entry in the heap is: (priority, insertion_time, item)
        # insertion_time is a monotonic counter to ensure stable ordering for ties.
        self._heap = []
        # A dictionary mapping item -> (priority, insertion_time) for O(1) lookup and updates.
        self._item_info = {}
        # A counter for assigning insertion times.
        self._counter = 0
        # We need to handle lazy deletion for updates. When an item's priority is updated,
        # the old entry remains in the heap but is marked as stale.
        # We'll track which heap entries are still valid.
        # Actually, a cleaner approach: when updating, we don't remove the old entry from the heap.
        # Instead, we add a new entry with the new priority and time. When popping, we check
        # if the entry matches the current info for that item. If not, it's stale and we skip it.
        # But we also need to know if an item is still in the queue. The _item_info dict handles that.

    def push(self, item, priority):
        """Add item with the given priority. Raises ValueError if item is already in the queue."""
        if item in self._item_info:
            raise ValueError(f"Item {item!r} is already in the queue")
        now = self._counter
        self._counter += 1
        heapq.heappush(self._heap, (priority, now, item))
        self._item_info[item] = (priority, now)

    def pop(self):
        """Remove and return (item, priority) for the first item. Raises IndexError if empty."""
        while self._heap:
            priority, now, item = heapq.heappop(self._heap)
            # Check if this entry is still valid (i.e., matches current info for the item)
            if item in self._item_info:
                curr_priority, curr_now = self._item_info[item]
                if curr_priority == priority and curr_now == now:
                    del self._item_info[item]
                    return (item, priority)
                # Otherwise, this is a stale entry, continue to next
            # If item not in _item_info, it was already removed, skip
        raise IndexError("pop from an empty priority queue")

    def peek(self):
        """Return (item, priority) for the first item without removing it. Raises IndexError if empty."""
        while self._heap:
            priority, now, item = self._heap[0]
            # Check if this entry is still valid
            if item in self._item_info:
                curr_priority, curr_now = self._item_info[item]
                if curr_priority == priority and curr_now == now:
                    return (item, priority)
                # Stale entry, need to remove it from heap
                heapq.heappop(self._heap)
                continue
            # Item not in _item_info, stale
            heapq.heappop(self._heap)
        raise IndexError("peek from an empty priority queue")

    def update(self, item, priority):
        """Change the priority of an item. Raises KeyError if item is not in the queue."""
        if item not in self._item_info:
            raise KeyError(f"Item {item!r} is not in the queue")
        curr_priority, curr_now = self._item_info[item]
        # If the new priority is equal to the current one, nothing changes
        if priority == curr_priority:
            return
        # Otherwise, update the info and push a new heap entry
        now = self._counter
        self._counter += 1
        self._item_info[item] = (priority, now)
        heapq.heappush(self._heap, (priority, now, item))

    def remove(self, item):
        """Remove item from the queue and return its priority. Raises KeyError if not in queue."""
        if item not in self._item_info:
            raise KeyError(f"Item {item!r} is not in the queue")
        priority, now = self._item_info.pop(item)
        # The heap entry will be lazily cleaned up during pop/peek operations.
        return priority

    def priority(self, item):
        """Return the current priority of item. Raises KeyError if not in queue."""
        if item not in self._item_info:
            raise KeyError(f"Item {item!r} is not in the queue")
        return self._item_info[item][0]

    def __len__(self):
        """Return the number of items in the queue."""
        return len(self._item_info)

    def __contains__(self, item):
        """Return True if item is in the queue."""
        return item in self._item_info
```