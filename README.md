# ARC Prefix Cache Engine

An incremental batch-size-one implementation of the guide's cache-control layer: LRU, an ARC-derived fixed-split DBL baseline, ARC with ghost lists, deterministic hash-chained block keys, a simulator oracle, and a PyTorch block-pool/engine coordinator.

## Run

```bash
python -m unittest discover -s tests -v
python main.py
```

For the Hugging Face integration test, create a Python 3.12+ environment and install the dependencies:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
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

Use `BlockPool.from_model(model, n_blocks)` to allocate the pool from the model's layer count, KV-head count (including grouped-query attention), head dimension, dtype, and device. The integration test loads Hugging Face's public tiny random Llama model and checks cached-prefix logits against full prefill. For an entirely cached prompt, the engine recomputes its final block to obtain the required next-token logits; policy hit accounting is unchanged. Verify cached-prefix logits against full prefill before collecting GPU timings, then add CUDA-event TTFT timing and an optional gather kernel.

## Run a model

On a CUDA machine, serve a prompt and measure TTFT with CUDA events:

```bash
python scripts/serve_hf.py "Explain prefix caching." --device cuda
```

The script defaults to `Qwen/Qwen2.5-0.5B-Instruct`; it reports CUDA-event TTFT only on CUDA. CPU/MPS is supported only for development and reports wall-clock timing. Validate a target Qwen model on a CUDA host with:

```bash
RUN_CUDA_INTEGRATION=1 QWEN_MODEL=Qwen/Qwen2.5-0.5B-Instruct python -m unittest tests/test_qwen_cuda_equivalence.py -v
```

`test_engine_simulator_agreement.py` drives a deterministic windowed-Zipf workload through independently instantiated ARC engine and simulator policies, requiring their contiguous reusable-prefix hit counts to agree exactly.
