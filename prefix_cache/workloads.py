"""Deterministic windowed-Zipf request streams for cache experiments."""
from __future__ import annotations

import random
from collections.abc import Iterator


def windowed_zipf_requests(*, windows: int, requests_per_window: int = 512, documents: int = 128, document_tokens: int = 256, seed: int = 0) -> Iterator[list[int]]:
    """Yield document requests with popularity ranks reshuffled each window."""
    if min(windows, requests_per_window, documents, document_tokens) <= 0:
        raise ValueError("all workload dimensions must be positive")
    rng = random.Random(seed)
    corpus = [[doc * 1_000_000 + position for position in range(document_tokens)] for doc in range(documents)]
    for _ in range(windows):
        document_ids = list(range(documents)); rng.shuffle(document_ids)
        weights = [1.0 / (rank + 1) for rank in range(documents)]
        for rank in rng.choices(range(documents), weights=weights, k=requests_per_window):
            yield corpus[document_ids[rank]]
