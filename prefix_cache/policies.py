"""Eviction policies with the reporting and pinning needed by a block pool."""
from __future__ import annotations
from collections import OrderedDict
from collections.abc import Hashable, Iterable

class CacheFull(RuntimeError):
    """All resident entries are pinned for the active request."""

Key = Hashable

def _pop_lru(entries: OrderedDict[Key, None], pinned: set[Key]) -> Key | None:
    for key in entries:
        if key not in pinned:
            del entries[key]
            return key
    return None

class LRU:
    def __init__(self, capacity: int):
        if capacity <= 0: raise ValueError("capacity must be positive")
        self.capacity, self.entries = capacity, OrderedDict()
    def contains(self, key: Key) -> bool: return key in self.entries
    @property
    def resident(self) -> set[Key]: return set(self.entries)
    def access(self, key: Key, pinned: Iterable[Key] = ()) -> tuple[bool, list[Key]]:
        pinned_set = set(pinned)
        if key in self.entries:
            self.entries.move_to_end(key); return True, []
        evicted = []
        if len(self.entries) == self.capacity:
            victim = _pop_lru(self.entries, pinned_set)
            if victim is None: raise CacheFull("no unpinned LRU entry is available")
            evicted.append(victim)
        self.entries[key] = None
        return False, evicted

class ARC:
    """ARC with bounded ghost directories and a pin-safe fallback victim list."""
    def __init__(self, capacity: int):
        if capacity <= 0: raise ValueError("capacity must be positive")
        self.capacity, self.p = capacity, 0.0
        self.t1, self.t2 = OrderedDict(), OrderedDict()
        self.b1, self.b2 = OrderedDict(), OrderedDict()
        self._evicted = []
    def contains(self, key: Key) -> bool: return key in self.t1 or key in self.t2
    @property
    def resident(self) -> set[Key]: return set(self.t1) | set(self.t2)
    @property
    def directory(self) -> set[Key]: return self.resident | set(self.b1) | set(self.b2)
    def _trim_ghosts(self):
        while len(self.directory) > 2 * self.capacity: (self.b2 or self.b1).popitem(last=False)
    def _replace(self, in_b2: bool, pinned: set[Key]):
        prefer_t1 = bool(self.t1) and (len(self.t1) > self.p or (in_b2 and len(self.t1) == self.p) or not self.t2)
        choices = ((self.t1, self.b1), (self.t2, self.b2)) if prefer_t1 else ((self.t2, self.b2), (self.t1, self.b1))
        for source, ghost in choices:
            victim = _pop_lru(source, pinned)
            if victim is not None:
                ghost[victim] = None; self._evicted.append(victim); return
        raise CacheFull("all ARC residents are pinned")
    def access(self, key: Key, pinned: Iterable[Key] = ()) -> tuple[bool, list[Key]]:
        pinned_set, self._evicted = set(pinned), []
        if key in self.t1:
            del self.t1[key]; self.t2[key] = None; return True, []
        if key in self.t2:
            self.t2.move_to_end(key); return True, []
        if key in self.b1:
            self.p = min(self.capacity, self.p + max(1.0, len(self.b2) / len(self.b1)))
            self._replace(False, pinned_set); del self.b1[key]; self.t2[key] = None; self._trim_ghosts(); return False, self._evicted
        if key in self.b2:
            self.p = max(0.0, self.p - max(1.0, len(self.b1) / len(self.b2)))
            self._replace(True, pinned_set); del self.b2[key]; self.t2[key] = None; self._trim_ghosts(); return False, self._evicted
        l1 = len(self.t1) + len(self.b1)
        if l1 == self.capacity:
            if len(self.t1) < self.capacity:
                self.b1.popitem(last=False); self._replace(False, pinned_set)
            else:
                victim = _pop_lru(self.t1, pinned_set)
                if victim is None: raise CacheFull("all ARC T1 entries are pinned")
                self._evicted.append(victim)
        elif l1 < self.capacity and len(self.directory) >= self.capacity:
            if len(self.directory) >= 2 * self.capacity: (self.b2 or self.b1).popitem(last=False)
            self._replace(False, pinned_set)
        self.t1[key] = None; self._trim_ghosts()
        return False, self._evicted

class DBL(ARC):
    """ARC-shaped baseline with a fixed target split rather than adaptive p."""
    def __init__(self, capacity: int, target_t1: float | None = None):
        super().__init__(capacity); self.fixed_p = capacity / 2 if target_t1 is None else float(target_t1)
        if not 0 <= self.fixed_p <= capacity: raise ValueError("target_t1 must be between 0 and capacity")
        self.p = self.fixed_p
    def access(self, key: Key, pinned: Iterable[Key] = ()) -> tuple[bool, list[Key]]:
        self.p = self.fixed_p; result = super().access(key, pinned); self.p = self.fixed_p; return result
