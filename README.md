# ARC Prefix Cache Engine

> **Measurement correction:** Existing `results/ttft*.csv` and the historical table below measured the full request path, including cache admission, rather than first-token latency. Their skipped-token figures also overcount fully cached prompts. They are retained as historical data and must not be used as TTFT or actual skipped-token results. New runs use wall-clock timing ending at first-token availability.

## Corrected exploratory experiments

On an RTX 4090, Qwen2.5-0.5B-Instruct FP16, PyTorch 2.16.0+cu132 and Transformers 5.27.1, the corrected wall-clock measurement runs from request entry until the first token is read, before admission and further decode. The GPU is synchronized before each measurement. Full-prefill and reconstructed-prefix final logits passed `atol=0.03, rtol=0.03` at each tested length; maximum absolute differences are in the CSV.

| Prompt tokens | Full prefill TTFT (ms) | Cached-prefix TTFT (ms) | Tokens actually skipped |
| ---: | ---: | ---: | ---: |
| 128 | 27.16 +/- 10.27 | 24.77 +/- 0.42 | 112 |
| 512 | 23.34 +/- 0.75 | 25.14 +/- 0.33 | 496 |
| 2,048 | 25.88 +/- 0.06 | 26.11 +/- 0.61 | 2,032 |
| 4,096 | 45.33 +/- 1.09 | 27.32 +/- 0.70 | 4,080 |
| 8,192 | 95.27 +/- 0.32 | 30.15 +/- 0.79 | 8,176 |

Values are mean +/- sample standard deviation over five consecutive trials. The first length includes first-run warmup overhead; its high variance makes it unsuitable for a performance claim. Each cached request recomputes its last 16-token block to produce logits. This is a small exploratory run, not a general hardware or model comparison. Raw results: [`prefill_lengths_corrected.csv`](results/prefill_lengths_corrected.csv).

The scan experiment used eight hot documents of 512 tokens; each of four cycles sampled 24 hot requests followed by 16 one-time scan documents. It used five seeds (7-11), 16 warmup requests per run, and three pool capacities. All engine prefix-hit counts matched the simulator per request.

| Pool blocks | Policy | Mean TTFT (ms) | Mean prefix blocks hit | Mean tokens actually skipped |
| ---: | --- | ---: | ---: | ---: |
| 64 | LRU | 22.51 +/- 0.23 | 3.73 | 57.87 |
| 64 | DBL | 22.33 +/- 0.07 | 2.53 | 39.27 |
| 64 | ARC | 22.44 +/- 0.06 | 3.64 | 56.49 |
| 128 | LRU | 22.68 +/- 0.07 | 7.96 | 123.31 |
| 128 | DBL | 22.64 +/- 0.13 | 6.53 | 101.27 |
| 128 | ARC | 22.72 +/- 0.10 | 8.44 | 130.89 |
| 256 | LRU | 22.98 +/- 0.10 | 12.44 | 192.89 |
| 256 | DBL | 22.84 +/- 0.06 | 10.09 | 156.38 |
| 256 | ARC | 23.32 +/- 0.03 | 16.71 | 259.02 |

TTFT values are mean +/- sample standard deviation of per-repeat means. Prefix hit rate is the mean blocks hit divided by 32 blocks per request; at 256 blocks, ARC hit 52.2% versus LRU's 38.9%, but did not reduce TTFT in this short-context scan run. Pool fractions in the CSV use the hot set as denominator; unique scan blocks expand the full working set. The workloads are synthetic, policy order is fixed, and there is no randomization against time drift. Results: [`scan_corrected.csv`](results/scan_corrected.csv), [`scan_corrected_summary.csv`](results/scan_corrected_summary.csv).

> **Status: in progress.** This is a small, batch-size-one research prototype for studying whether smarter KV-prefix-cache eviction improves time to first token (TTFT). It is not production inference infrastructure and does not yet include GPU experiment results.

## Why this exists

Long-context requests often share a document or system-prompt prefix. Recomputing that prefix wastes prefill work, while retaining every KV block eventually exhausts memory. This prototype compares three resident-cache policies:

- **LRU** - evicts the least recently used KV block.
- **DBL** - an ARC-shaped fixed-split baseline.
- **ARC** - Adaptive Replacement Cache, which balances recency and frequency using resident and ghost lists.

The question is practical: when a policy has a better cache hit rate on a changing, Zipf-like document workload, does that translate into lower end-to-end TTFT?

## Design

Each cacheable unit is a complete token block (16 tokens by default). Its key is a SHA-256 hash of the block plus the previous block's key, so the same local tokens at different prefix positions cannot alias their KV state.

```text
tokens -> chained full-block keys -> policy -> GPU block-pool slots
                                      |              |
                                      +--> evictions +--> gathered HF KV cache
                                                         -> suffix prefill -> first token
```

The policy owns residency; the engine maps a resident key to a preallocated KV slot. Policy access returns both a hit flag and evicted keys, allowing freed slots to return to the pool. Blocks introduced by the active request are pinned so they cannot evict one another mid-request.

## Implemented

- LRU, fixed-split DBL, and pin-safe ARC policies with eviction reporting.
- ARC ghost lists, adaptive target `p`, capacity/directory invariants, and pinning behavior.
- A deterministic simulator oracle and a windowed-Zipf workload generator.
- Hash-chained full-block identities.
- A PyTorch block pool with model-derived KV geometry.
- Hugging Face `DynamicCache` and legacy-cache reconstruction.
- Suffix prefill, greedy decode, KV block extraction, and an all-cache-hit fallback that recomputes only the final block to obtain logits.
- A source-checkout CLI for Qwen-class causal models.
- CUDA-event TTFT timing on CUDA, plus an explicitly labeled wall-clock fallback for CPU/MPS development.
- Tests for policy invariants, engine/simulator agreement, model pool geometry, and cached-prefix logit equivalence with a tiny public Llama model.

## Not implemented or not measured yet

- A completed NVIDIA CUDA run against a Qwen-class model.
- TTFT P50/P95 experiment tables for LRU, DBL, and ARC.
- A custom CUDA/Triton gather kernel and its bandwidth comparison with PyTorch indexing.
- Profiler traces, result CSVs, and a reproducible experiment harness.
- Concurrent requests, batching, request scheduling, cache persistence, or production memory management.

## Quick start

Use Python 3.12+ and install the optional model runtime:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The default test suite runs policy and CPU model checks. The CUDA/Qwen integration test is skipped unless explicitly enabled on a CUDA host.

## Serve one request

The CLI defaults to `Qwen/Qwen2.5-0.5B-Instruct` and emits generated text, reusable-prefix block hits, and TTFT.

```bash
python scripts/serve_hf.py "Explain prefix caching." --device cuda
```

For a low-cost CPU smoke test with the tiny public model:

```bash
python scripts/serve_hf.py "cache test" \
  --model hf-internal-testing/tiny-random-LlamaForCausalLM \
  --device cpu --pool-blocks 16 --block-size 4 --max-new-tokens 3
```

Only CUDA uses CUDA events and yields a GPU-valid TTFT measurement. CPU/MPS output is useful for functional development only.

## Validate a target Qwen model on CUDA

Run the cache-reconstruction equivalence check before recording any measurements. It compares final logits from a full prefill with those from a gathered cached prefix plus suffix prefill.

```bash
RUN_CUDA_INTEGRATION=1 \
QWEN_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
python -m unittest tests/test_qwen_cuda_equivalence.py -v
```

The test uses an FP16 tolerance of `3e-2` to accommodate attention-kernel accumulation order across separate prefill calls. A failure means the cache layout, positions, or model cache API must be fixed before interpreting any benchmark.

## Policy and correctness notes

`access(key, pinned)` returns `(hit, evicted_keys)`. Evictions only report resident keys, never ghost entries; the engine returns their slots to the free list. If every resident block is pinned, the policy raises `CacheFull`, signaling that the pool is too small for that request.

ARC ordinarily chooses a preferred victim list. When every entry there is pinned, this prototype falls back to the other resident list. That intentionally bends strict ARC semantics to protect request-local pinning and should be kept in mind when comparing against a textbook ARC implementation.

The engine reports only **contiguous reusable-prefix hits**. A later block may still be resident after an earlier block misses, but it cannot safely skip computation because positions and preceding KV states are missing. The simulator follows the same policy-touch order and tests that its per-request prefix-hit count matches the engine exactly.

## Project layout

```text
prefix_cache/
  policies.py       LRU, DBL, ARC, pinning, eviction reporting
  keys.py           chained full-block keys
  simulator.py      policy oracle
  engine.py         slots, pool, and serving coordinator
  huggingface.py    Hugging Face prefill/decode/cache adapter
  timing.py         CUDA-event TTFT measurement
  workloads.py      deterministic windowed-Zipf requests
scripts/serve_hf.py runnable model-serving entry point
tests/              policy, engine, workload, and integration checks
```

## Next milestones

1. Run and record the Qwen CUDA equivalence test.
2. Run LRU, DBL, and ARC over multiple pool sizes and save repeatable CSV results.
3. Measure TTFT, skipped prefill tokens, and pool memory.
4. Add and benchmark the gather kernel; capture profiler traces.
5. Publish the measured results and limitations.

## Run the initial experiment matrix

On CUDA, the checked-in runner uses a fixed seed and a reshuffled windowed-Zipf workload. It verifies every engine request against an independent simulator before writing one raw row per policy, pool size, and repeat.

```bash
python scripts/run_experiments.py --repeats 3 --output results/ttft.csv
```

The defaults are intentionally modest (16 synthetic documents, 128 tokens each, three pool fractions). Increase request count, repeats, and document length only after the initial CUDA validation succeeds.

## Measured CUDA prototype results

The first completed CUDA matrix used `Qwen/Qwen2.5-0.5B-Instruct` in FP16 on one RTX 4090 (driver `595.104.02`, CUDA runtime `13.2`, PyTorch `2.15.0+cu132`). It used 16 synthetic 128-token documents, windowed-Zipf request sampling with reshuffled ranks, 96 requests per run (16 warmups), five fixed-seed repeats, 16-token blocks, and exact simulator/engine agreement on every request. Raw observations, aggregate statistics, and machine/run metadata are in [`results/`](results/).

| Pool blocks (% unique) | Policy | Mean TTFT (ms, mean +/- sd) | P95 TTFT (ms, mean) | Prefix blocks hit (mean +/- sd) |
| --- | --- | ---: | ---: | ---: |
| 16 (12.5%) | LRU | 22.62 +/- 0.16 | 23.83 | 1.98 +/- 0.24 |
| 16 (12.5%) | DBL | 22.68 +/- 0.30 | 23.94 | 1.20 +/- 0.35 |
| 16 (12.5%) | ARC | 22.71 +/- 0.22 | 23.87 | 2.10 +/- 0.54 |
| 32 (25%) | LRU | 22.39 +/- 0.26 | 23.83 | 3.62 +/- 0.42 |
| 32 (25%) | DBL | 22.54 +/- 0.18 | 23.96 | 2.88 +/- 0.22 |
| 32 (25%) | ARC | 22.42 +/- 0.13 | 23.88 | 3.46 +/- 0.29 |
| 64 (50%) | LRU | 22.16 +/- 0.12 | 23.60 | 5.80 +/- 0.34 |
| 64 (50%) | DBL | 22.10 +/- 0.15 | 23.78 | 5.44 +/- 0.54 |
| 64 (50%) | ARC | 22.13 +/- 0.31 | 23.73 | 5.58 +/- 0.54 |
| 128 (100%) | LRU | 22.03 +/- 0.44 | 23.42 | 7.30 +/- 0.16 |
| 128 (100%) | DBL | 21.72 +/- 0.16 | 22.81 | 7.30 +/- 0.16 |
| 128 (100%) | ARC | 21.75 +/- 0.18 | 23.02 | 7.30 +/- 0.16 |

### Interpretation and limitations

This matrix validates real CUDA cache reconstruction, event-based timing, and exact policy-oracle agreement. It does **not** establish an ARC advantage: ARC only marginally changed hit counts in this synthetic workload, and the observed TTFT differences are within a few tenths of a millisecond. The runner has no custom gather kernel yet, the model is small, requests are batch-size one, and the workload is synthetic. Treat these as prototype measurements rather than a general policy ranking.
