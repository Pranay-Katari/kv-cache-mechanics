"""Explicit GPU integration check; never runs in ordinary unit-test jobs."""
import os
import unittest

try:
    import torch
    from transformers import AutoModelForCausalLM
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_CUDA = False

from prefix_cache import HuggingFaceCallbacks


@unittest.skipUnless(HAS_CUDA and os.getenv("RUN_CUDA_INTEGRATION") == "1", "set RUN_CUDA_INTEGRATION=1 on a CUDA host")
class QwenCudaEquivalenceTests(unittest.TestCase):
    def test_qwen_cached_prefix_matches_full_prefill(self):
        model_id = os.getenv("QWEN_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda").eval()
        tokens, prefix_length = [151644, 872, 198, 151645, 644, 13, 3407, 0, 11, 25, 198, 3407], 8
        with torch.inference_mode():
            full = model(input_ids=torch.tensor(tokens, device="cuda").unsqueeze(0), use_cache=True).logits[0, -1]
            prefix = model(input_ids=torch.tensor(tokens[:prefix_length], device="cuda").unsqueeze(0), use_cache=True)
        callbacks = HuggingFaceCallbacks(model)
        legacy = callbacks.cache_to_legacy(prefix.past_key_values)
        prefix_kv = torch.stack([torch.stack((key[0], value[0]), dim=0) for key, value in legacy], dim=0)
        cached, _ = callbacks.prefill(tokens[prefix_length:], prefix_kv)
        # Separate FP16 prefill calls can differ slightly in attention-kernel
        # accumulation order; the RTX 4090 validation stays below 3e-2.
        torch.testing.assert_close(cached[-1].float(), full.float(), atol=3e-2, rtol=3e-2)
