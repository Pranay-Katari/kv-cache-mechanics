"""Compare cold and cached-prefix first-token latency on CUDA."""
import argparse
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    parser.add_argument('--lengths', default='128,512,2048,4096,8192')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', default='results/prefill_lengths.csv')
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM
    from prefix_cache import LRU, BlockPool, HuggingFaceCallbacks, PrefixCacheEngine
    from prefix_cache.timing import measure_ttft
    if not torch.cuda.is_available(): raise SystemExit('CUDA required')
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to('cuda').eval()
    rows = []
    for length in map(int, args.lengths.split(',')):
        tokens = [i % (model.config.vocab_size - 1) + 1 for i in range(length)]
        prefix_length = length - 16
        ids = torch.tensor([tokens], device='cuda')
        with torch.inference_mode():
            full_logits = model(input_ids=ids, use_cache=True).logits[0, -1].float()
            prefix_out = model(input_ids=ids[:, :prefix_length], use_cache=True)
        validation = HuggingFaceCallbacks(model)
        layers = validation.cache_to_legacy(prefix_out.past_key_values)
        prefix_kv = torch.stack([torch.stack((k[0], v[0])) for k, v in layers])
        cached_logits, _ = validation.prefill(tokens[prefix_length:], prefix_kv)
        max_diff = (cached_logits[-1].float() - full_logits).abs().max().item()
        torch.testing.assert_close(cached_logits[-1].float(), full_logits, atol=0.03, rtol=0.03)
        del full_logits, prefix_out, layers, prefix_kv, cached_logits
        capacity = (length + 15) // 16
        callbacks = HuggingFaceCallbacks(model)
        engine = PrefixCacheEngine(BlockPool.from_model(model, capacity), LRU(capacity), callbacks.prefill, callbacks.decode, callbacks.block_slice)
        cold, warm = [], []
        for _ in range(args.repeats):
            fresh = PrefixCacheEngine(engine.pool, LRU(capacity), callbacks.prefill, callbacks.decode, callbacks.block_slice)
            cold_result, cold_ms, _, _ = measure_ttft(fresh, tokens, 1)
            warm_result, warm_ms, _, skipped = measure_ttft(fresh, tokens, 1)
            if cold_result[0] != warm_result[0]: raise AssertionError('cached first token differs')
            cold.append(cold_ms); warm.append(warm_ms)
        rows.append({'length': length, 'skipped_tokens': skipped, 'max_logit_abs_diff': max_diff, 'cold_mean_ms': statistics.mean(cold), 'cold_std_ms': statistics.stdev(cold), 'cached_mean_ms': statistics.mean(warm), 'cached_std_ms': statistics.stdev(warm)})
        print(rows[-1], flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)


if __name__ == '__main__': main()
