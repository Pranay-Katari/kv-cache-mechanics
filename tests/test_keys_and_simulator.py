import unittest
from prefix_cache import ARC, CacheSimulator, block_keys

class KeyAndSimulatorTests(unittest.TestCase):
    def test_only_full_blocks_are_cacheable_and_keys_are_prefix_chained(self):
        self.assertEqual(block_keys(range(15), 16), [])
        keys = block_keys(range(48), 16)
        self.assertEqual(len(keys), 3); self.assertEqual(keys[0], block_keys(range(16), 16)[0])
        self.assertNotEqual(keys[1], block_keys(range(16, 32), 16)[0])
    def test_simulator_counts_contiguous_prefix_hits(self):
        simulator = CacheSimulator(ARC(4), block_size=2)
        self.assertEqual(simulator.serve([1, 2, 3, 4]).hits, 0)
        self.assertEqual(simulator.serve([1, 2, 3, 4, 5, 6]).hits, 2)
