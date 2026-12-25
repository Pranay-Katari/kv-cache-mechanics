"""Run a batch-size-one prefix-cache request against a Hugging Face causal LM."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Support direct execution from a source checkout without package installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--pool-blocks", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--device", default="cuda", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--policy", default="arc", choices=("arc", "lru", "dbl"))
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from prefix_cache import ARC, DBL, LRU, BlockPool, HuggingFaceCallbacks, PrefixCacheEngine
    from prefix_cache.timing import measure_ttft

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; pass --device mps or --device cpu for development only")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(args.device).eval()
    pool = BlockPool.from_model(model, args.pool_blocks, args.block_size)
    policy_class = {"arc": ARC, "lru": LRU, "dbl": DBL}[args.policy]
    callbacks = HuggingFaceCallbacks(model)
    engine = PrefixCacheEngine(pool, policy_class(pool.n_blocks), callbacks.prefill, callbacks.decode, callbacks.block_slice, args.block_size)
    token_ids = tokenizer(args.prompt, add_special_tokens=True).input_ids
    (first, rest, hits), ttft_ms, source, skipped = measure_ttft(engine, token_ids, args.max_new_tokens)
    print(tokenizer.decode([first, *rest], skip_special_tokens=True))
    print(f"cached_blocks={hits} skipped_tokens={skipped} ttft_ms={ttft_ms:.2f} timing={source}")


if __name__ == "__main__":
    main()
