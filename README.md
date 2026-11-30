# ARC Prefix Cache Engine

An incremental batch-size-one implementation of the guide's cache-control layer: LRU, an ARC-derived fixed-split DBL baseline, ARC with ghost lists, deterministic hash-chained block keys, a simulator oracle, and a PyTorch block-pool/engine coordinator.

## Run

```bash
python -m unittest discover -s tests -v
python main.py
```

`access(key, pinned)` returns `(hit, evicted_keys)`. Evicted resident keys free mapped pool slots; request-owned blocks remain pinned during admission. `CacheFull` means the pool cannot hold that request. ARC falls back to the non-preferred list when its preferred victims are pinned, deliberately bending strict ARC for safety.

## Hugging Face integration

`HuggingFaceCallbacks` supplies the real `prefill`, `decode`, and `block_slice` callbacks. It reconstructs a current Transformers `DynamicCache` from gathered slots (or an older legacy tuple cache), explicitly provides positions, and greedily decodes after the first sampled token.

```python
from prefix_cache import ARC, BlockPool, HuggingFaceCallbacks, PrefixCacheEngine

callbacks = HuggingFaceCallbacks(model)  # model is an AutoModelForCausalLM in eval mode
engine = PrefixCacheEngine(
    pool, ARC(pool.n_blocks), callbacks.prefill, callbacks.decode, callbacks.block_slice
)
first_token, remaining_tokens, cached_blocks = engine.serve(token_ids, max_new_tokens=32)
```

The pool dimensions must match the model's KV-head count and head dimension. For an entirely cached prompt, the engine recomputes its final block to obtain the required next-token logits; policy hit accounting is unchanged. Verify cached-prefix logits against full prefill before collecting GPU timings, then add CUDA-event TTFT timing and an optional gather kernel.
