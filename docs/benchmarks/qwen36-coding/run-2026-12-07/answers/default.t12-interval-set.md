```python
class IntervalSet:
    def __init__(self):
        # Store intervals as a sorted list of (start, end) tuples, disjoint and non-touching
        self._intervals = []
    
    def _validate_range(self, start, end):
        if start > end:
            raise ValueError("start must be <= end")
    
    def add(self, start: int, end: int) -> None:
        self._validate_range(start, end)
        if start == end:
            return
        
        new_interval = (start, end)
        merged = [new_interval]
        
        # Merge with existing intervals that overlap or touch
        new_intervals = []
        for (s, e) in self._intervals:
            # Check if current interval overlaps or touches with new_interval
            # Two intervals [a,b) and [c,d) overlap or touch if a < d and c < b
            # But since we're merging, we need to check if they intersect or are adjacent
            # Touching means one's end equals the other's start
            if e <= start:
                # Current interval is entirely before new_interval, keep it
                new_intervals.append((s, e))
            elif s >= end:
                # Current interval is entirely after new_interval, keep it
                new_intervals.append((s, e))
            else:
                # Overlap or touch: merge
                # Update the merged interval
                merged_start = min(merged[-1][0], s)
                merged_end = max(merged[-1][1], e)
                merged[-1] = (merged_start, merged_end)
        
        # Add back the non-merged intervals
        self._intervals = new_intervals + list(merged)
        # Sort by start
        self._intervals.sort(key=lambda x: x[0])
    
    def remove(self, start: int, end: int) -> None:
        self._validate_range(start, end)
        if start == end:
            return
        
        new_intervals = []
        for (s, e) in self._intervals:
            # Check if this interval overlaps with [start, end)
            if e <= start or s >= end:
                # No overlap, keep as is
                new_intervals.append((s, e))
            else:
                # There is overlap. Split or trim the interval.
                # The interval [s, e) has overlap with [start, end)
                # Part before the removal: [s, min(e, start))
                if s < start:
                    new_intervals.append((s, start))
                # Part after the removal: [max(s, end), e)
                if end < e:
                    new_intervals.append((end, e))
        
        self._intervals = new_intervals
    
    def gaps(self, start: int, end: int) -> list[tuple[int, int]]:
        self._validate_range(start, end)
        if start == end:
            return []
        
        result = []
        current = start
        
        for (s, e) in self._intervals:
            if e <= start:
                # Interval is entirely before our range, skip
                continue
            if s >= end:
                # Interval is entirely after our range, stop
                break
            # There is overlap with [start, end)
            # The gap is from current to s (if current < s)
            if current < s:
                result.append((current, s))
            # Update current to the end of this interval
            if e > current:
                current = e
        
        # After processing all intervals, if current < end, there's a gap
        if current < end:
            result.append((current, end))
        
        return result
    
    def __contains__(self, x: int) -> bool:
        # Binary search for efficiency
        lo, hi = 0, len(self._intervals)
        while lo < hi:
            mid = (lo + hi) // 2
            s, e = self._intervals[mid]
            if x < s:
                hi = mid
            elif x >= e:
                lo = mid + 1
            else:
                return True
        return False
    
    def intervals(self) -> list[tuple[int, int]]:
        return list(self._intervals)
    
    def total(self) -> int:
        total = 0
        for (s, e) in self._intervals:
            total += e - s
        return total
```