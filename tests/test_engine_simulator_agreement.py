import unittest

from prefix_cache import ARC, CacheSimulator, PrefixCacheEngine
from prefix_cache.workloads import windowed_zipf_requests


class _Logits:
    def __getitem__(self, _): return self
    def argmax(self): return self
    def item(self): return 0


class _Pool:
    def __init__(self, n_blocks): self.n_blocks = n_blocks
    def gather(self, slots): return type("Prefix", (), {"shape": (1, 2, 1, len(slots) * 2, 1)})()
    def write(self, slot, block): pass


class EngineSimulatorAgreementTests(unittest.TestCase):
    def test_windowed_zipf_hit_counts_match_exactly(self):
        capacity, block_size = 12, 2
        engine_policy, simulator_policy = ARC(capacity), ARC(capacity)
        engine = PrefixCacheEngine(_Pool(capacity), engine_policy, lambda suffix, prefix: (_Logits(), object()), lambda *_: [], lambda *_: None, block_size)
        simulator = CacheSimulator(simulator_policy, block_size)
        requests = windowed_zipf_requests(windows=3, requests_per_window=25, documents=10, document_tokens=6, seed=9)
        for request in requests:
            _, _, engine_hits = engine.serve(request, 1)
            self.assertEqual(engine_hits, simulator.serve(request).hits)
