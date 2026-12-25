"""Accurate TTFT timing for asynchronous CUDA execution."""
from __future__ import annotations

import time


def measure_ttft(engine, tokens, max_new_tokens: int):
    """Serve once and return ``(result, milliseconds, timing_source)``.

    Wall time ends when the first token is available, before admission and
    decode. The elapsed value includes CPU policy and GPU synchronization.
    """
    import torch

    device = engine.pool.data.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    observation = {}
    def first_token(skipped):
        observation["ms"] = (time.perf_counter() - started) * 1_000
        observation["skipped"] = skipped
    result = engine.serve(tokens, max_new_tokens, on_first_token=first_token)
    return result, observation["ms"], "wall-clock-first-token", observation["skipped"]
