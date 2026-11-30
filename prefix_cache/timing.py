"""Accurate TTFT timing for asynchronous CUDA execution."""
from __future__ import annotations

import time


def measure_ttft(engine, tokens, max_new_tokens: int):
    """Serve once and return ``(result, milliseconds, timing_source)``.

    CUDA events measure device work. Other devices use wall time only as a
    development fallback; it is not a GPU TTFT measurement.
    """
    import torch

    device = engine.pool.data.device
    if device.type == "cuda":
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        result = engine.serve(tokens, max_new_tokens)
        end.record()
        end.synchronize()
        return result, start.elapsed_time(end), "cuda-event"
    started = time.perf_counter()
    result = engine.serve(tokens, max_new_tokens)
    return result, (time.perf_counter() - started) * 1_000, "wall-clock-development-only"
