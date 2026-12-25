import unittest

from prefix_cache import LRU, PrefixCacheEngine


class _Logits:
    def __getitem__(self, _): return self
    def argmax(self): return self
    def item(self): return 7


class _Pool:
    n_blocks = 4
    def __init__(self): self.gathers = []
    def gather(self, slots): self.gathers.append(list(slots)); return type("Prefix", (), {"shape": (1, 2, 1, len(slots) * 2, 1)})()
    def write(self, slot, block): pass


class EngineFlowTests(unittest.TestCase):
    def test_fully_cached_prompt_recomputes_final_block_for_logits(self):
        pool, policy = _Pool(), LRU(4)
        suffixes = []
        def prefill(suffix, _prefix): suffixes.append(list(suffix)); return _Logits(), object()
        engine = PrefixCacheEngine(pool, policy, prefill, lambda first, _limit: [], lambda *_: None, block_size=2)
        engine.serve([1, 2, 3, 4], 1)  # populate both block slots
        engine.serve([1, 2, 3, 4], 1)
        self.assertEqual(suffixes[-1], [3, 4])
        self.assertEqual(len(pool.gathers[-1]), 1)

    def test_partial_last_block_keeps_all_cached_blocks(self):
        pool, policy = _Pool(), LRU(4)
        suffixes, skipped = [], []
        def prefill(suffix, _prefix):
            suffixes.append(list(suffix))
            return _Logits(), object()
        engine = PrefixCacheEngine(pool, policy, prefill, lambda *_: [], lambda *_: None, block_size=2)
        engine.serve([1, 2, 3, 4, 5], 1)
        engine.serve([1, 2, 3, 4, 5], 1, on_first_token=skipped.append)
        self.assertEqual(suffixes[-1], [5])
        self.assertEqual(skipped, [4])
