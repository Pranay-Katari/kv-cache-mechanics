"""Quick policy simulator demo; run with ``python main.py``."""

from prefix_cache import ARC, CacheSimulator


if __name__ == "__main__":
    simulator = CacheSimulator(ARC(capacity=8))
    requests = [list(range(32)), list(range(16)) + list(range(100, 116)), list(range(32))]
    for request in requests:
        print(simulator.serve(request))
