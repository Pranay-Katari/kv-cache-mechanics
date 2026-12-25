"""Run a small, reproducible LRU/DBL/ARC TTFT experiment matrix on CUDA."""
from __future__ import annotations

import argparse
import csv
import random
import statistics
from pathlib import Path
import sys

# Support direct execution from a source checkout without package installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def requests(*, documents: int, tokens_per_document: int, requests_per_window: int, windows: int, vocab_size: int, seed: int):
    """Windowed-Zipf documents with ranks reshuffled in each window."""
    rng = random.Random(seed)
    corpus = [[(doc * 10_007 + position + 1) % (vocab_size - 1) + 1 for position in range(tokens_per_document)] for doc in range(documents)]
    for _ in range(windows):
        order = list(range(documents)); rng.shuffle(order)
        weights = [1 / (rank + 1) for rank in range(documents)]
        for rank in rng.choices(range(documents), weights=weights, k=requests_per_window):
            yield corpus[order[rank]]


def scan_requests(*, hot_documents, scan_documents, tokens_per_document, cycles, vocab_size, seed):
    rng = random.Random(seed)
    def document(doc):
        return [((doc * 10007 + i) % (vocab_size - 1)) + 1 for i in range(tokens_per_document)]
    hot = [document(i) for i in range(hot_documents)]
    for cycle in range(cycles):
        for _ in range(hot_documents * 3):
            yield hot[rng.randrange(hot_documents)]
        for i in range(scan_documents):
            yield document(hot_documents + cycle * scan_documents + i)


def percentile(values, p):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * p))]


def run_one(*, policy_class, capacity, model, block_size, request_stream, warmup):
    from prefix_cache import BlockPool, CacheSimulator, HuggingFaceCallbacks, PrefixCacheEngine
    from prefix_cache.timing import measure_ttft

    pool = BlockPool.from_model(model, capacity, block_size)
    callbacks = HuggingFaceCallbacks(model)
    engine = PrefixCacheEngine(pool, policy_class(capacity), callbacks.prefill, callbacks.decode, callbacks.block_slice, block_size)
    oracle = CacheSimulator(policy_class(capacity), block_size)
    timings, hits, skipped_tokens = [], [], []
    for index, request in enumerate(request_stream):
        (first, _rest, engine_hits), elapsed_ms, source, skipped = measure_ttft(engine, request, 1)
        simulator_hits = oracle.serve(request).hits
        if engine_hits != simulator_hits:
            raise AssertionError(f"simulator mismatch at request {index}: {engine_hits} != {simulator_hits}")
        if index >= warmup:
            timings.append(elapsed_ms); hits.append(engine_hits); skipped_tokens.append(skipped)
    return {
        "ttft_mean_ms": statistics.fmean(timings),
        "ttft_p50_ms": percentile(timings, 0.50),
        "ttft_p95_ms": percentile(timings, 0.95),
        "mean_prefix_blocks_hit": statistics.fmean(hits),
        "mean_prefill_tokens_skipped": statistics.fmean(skipped_tokens),
        "timing_source": source,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output", default="results/ttft.csv")
    parser.add_argument("--documents", type=int, default=16)
    parser.add_argument("--document-tokens", type=int, default=128)
    parser.add_argument("--requests-per-window", type=int, default=32)
    parser.add_argument("--windows", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--pool-fractions", default="0.125,0.25,0.5")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workload", choices=("zipf", "scan"), default="zipf")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM
    from prefix_cache import ARC, DBL, LRU
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required: TTFT experiments use CUDA events")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to("cuda").eval()
    unique_blocks = args.documents * (args.document_tokens // args.block_size)
    capacities = [max(1, round(unique_blocks * float(fraction))) for fraction in args.pool_fractions.split(",")]
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for repeat in range(args.repeats):
        for capacity in capacities:
            for name, policy_class in (("LRU", LRU), ("DBL", DBL), ("ARC", ARC)):
                if args.workload == "scan":
                    stream = list(scan_requests(hot_documents=args.documents, scan_documents=args.requests_per_window, tokens_per_document=args.document_tokens, cycles=args.windows, vocab_size=model.config.vocab_size, seed=args.seed + repeat))
                else:
                    stream = list(requests(documents=args.documents, tokens_per_document=args.document_tokens, requests_per_window=args.requests_per_window, windows=args.windows, vocab_size=model.config.vocab_size, seed=args.seed + repeat))
                result = run_one(policy_class=policy_class, capacity=capacity, model=model, block_size=args.block_size, request_stream=stream, warmup=args.warmup)
                row = {"policy": name, "repeat": repeat, "pool_blocks": capacity, "pool_fraction_unique_blocks": capacity / unique_blocks, "requests_measured": len(stream) - args.warmup, **result}
                rows.append(row); print(row, flush=True)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
