import random
import unittest
from prefix_cache import ARC, DBL, LRU, CacheFull

class PolicyTests(unittest.TestCase):
    def test_random_accesses_respect_capacity_pins_and_residency(self):
        for factory in (LRU, ARC, DBL):
            rng = random.Random(7)
            for _ in range(30):
                cache = factory(5)
                for _ in range(100):
                    key = rng.randrange(12); before = cache.contains(key)
                    pinned = set(rng.sample(list(cache.resident), rng.randrange(len(cache.resident) + 1)))
                    try: hit, evicted = cache.access(key, pinned)
                    except CacheFull:
                        self.assertTrue(cache.resident <= pinned); continue
                    self.assertEqual(hit, before); self.assertFalse(set(evicted) & pinned); self.assertIn(key, cache.resident)
                    self.assertLessEqual(len(cache.resident), cache.capacity)
                    if isinstance(cache, ARC):
                        groups = [set(cache.t1), set(cache.t2), set(cache.b1), set(cache.b2)]
                        self.assertEqual(sum(map(len, groups)), len(set().union(*groups)))
                        self.assertLessEqual(len(cache.directory), 2 * cache.capacity); self.assertTrue(0 <= cache.p <= cache.capacity)
    def test_arc_hand_trace(self):
        cache = ARC(2)
        for key in "ABACB": cache.access(key)
        self.assertEqual(set(cache.t1), {"C"}); self.assertEqual(set(cache.t2), {"B"}); self.assertEqual(set(cache.b2), {"A"}); self.assertEqual(cache.p, 1)
    def test_all_pinned_cache_raises(self):
        cache = LRU(1); cache.access("a")
        with self.assertRaises(CacheFull): cache.access("b", {"a"})
