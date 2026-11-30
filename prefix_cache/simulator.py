"""Policy oracle following exactly the engine's policy call order."""
from dataclasses import dataclass
from collections.abc import Sequence
from .keys import block_keys

@dataclass(frozen=True)
class RequestResult:
    hits: int; misses: int; evicted: tuple[str, ...]

class CacheSimulator:
    def __init__(self, policy, block_size: int = 16): self.policy, self.block_size = policy, block_size
    def serve(self, tokens: Sequence[int]) -> RequestResult:
        keys = block_keys(tokens, self.block_size); hits = 0
        while hits < len(keys) and self.policy.contains(keys[hits]): hits += 1
        pinned = set(keys[:hits])
        for key in keys[:hits]: self.policy.access(key, pinned)
        evicted = []
        for key in keys[hits:]:
            hit, victims = self.policy.access(key, pinned)
            # A later block can be resident even after an earlier prefix block
            # was evicted. It cannot be reused for this request, but it must be
            # touched exactly as the engine does so policy state stays aligned.
            evicted.extend(victims); pinned.add(key)
        return RequestResult(hits, len(keys) - hits, tuple(evicted))
