"""Real-model validation. Run after installing ``torch transformers``."""
import unittest

try:
    import torch
    from transformers import AutoModelForCausalLM
    HAS_MODEL_DEPS = True
except ImportError:
    HAS_MODEL_DEPS = False

from prefix_cache import BlockPool, HuggingFaceCallbacks


@unittest.skipUnless(HAS_MODEL_DEPS, "requires torch and transformers")
class HuggingFaceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = AutoModelForCausalLM.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM")
        cls.model.eval()

    def test_pool_uses_model_kv_geometry(self):
        pool = BlockPool.from_model(self.model, n_blocks=3, block_size=4)
        self.assertEqual(tuple(pool.data.shape), (3, 2, 2, 4, 4, 4))

    def test_cached_prefix_logits_match_full_prefill(self):
        tokens = [1, 7, 3, 12, 8, 2, 5, 9, 4, 11, 6, 10]
        prefix_length = 8
        with torch.inference_mode():
            full = self.model(input_ids=torch.tensor(tokens).unsqueeze(0), use_cache=True).logits[0, -1]
            prefix_output = self.model(input_ids=torch.tensor(tokens[:prefix_length]).unsqueeze(0), use_cache=True)
        callbacks = HuggingFaceCallbacks(self.model)
        legacy = callbacks.cache_to_legacy(prefix_output.past_key_values)
        prefix_kv = torch.stack([torch.stack((key[0], value[0]), dim=0) for key, value in legacy], dim=0)
        cached, _ = callbacks.prefill(tokens[prefix_length:], prefix_kv)
        torch.testing.assert_close(cached[-1].float(), full.float(), atol=1e-5, rtol=1e-5)
