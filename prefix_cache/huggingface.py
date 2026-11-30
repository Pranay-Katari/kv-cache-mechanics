"""Hugging Face causal-LM callbacks for :class:`PrefixCacheEngine`.

The adapter owns the mutable cache produced while serving one request.  It is
therefore intentionally batch-size-one and not thread-safe, matching the
engine's scope.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal


CacheFormat = Literal["dynamic", "legacy"]


class HuggingFaceCallbacks:
    """Adapt a ``PreTrainedModel``-style causal LM to the prefix-cache engine.

    ``DynamicCache`` is the default used by current Transformers releases;
    ``cache_format='legacy'`` supports older models accepting a tuple of
    per-layer ``(key, value)`` tensors.  KV tensors use the canonical shape
    ``[batch, kv_heads, sequence, head_dim]``.
    """

    def __init__(self, model, *, cache_format: CacheFormat = "dynamic"):
        if cache_format not in ("dynamic", "legacy"):
            raise ValueError("cache_format must be 'dynamic' or 'legacy'")
        self.model = model
        self.cache_format = cache_format
        self._cache = None
        self._prefix_length = 0

    @property
    def device(self):
        try:
            return self.model.device
        except AttributeError:
            return next(self.model.parameters()).device

    @staticmethod
    def gathered_to_legacy(prefix_kv):
        """Convert pool layout ``[L, 2, H, T, D]`` to legacy HF cache data."""
        if prefix_kv.ndim != 5 or prefix_kv.shape[1] != 2:
            raise ValueError("prefix_kv must have shape [layers, 2, heads, tokens, head_dim]")
        return tuple((prefix_kv[layer, 0].unsqueeze(0), prefix_kv[layer, 1].unsqueeze(0)) for layer in range(prefix_kv.shape[0]))

    @staticmethod
    def cache_to_legacy(cache):
        """Normalize a modern Cache object or old tuple cache to legacy form."""
        if cache is None:
            return ()
        layers = cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else tuple(cache)
        # Transformers 5 iterates DynamicCache as (key, value, auxiliary)
        # triples, while previous releases exposed pairs.
        return tuple((layer[0], layer[1]) for layer in layers)

    def make_cache(self, prefix_kv):
        legacy = self.gathered_to_legacy(prefix_kv)
        if self.cache_format == "legacy":
            return legacy
        try:
            from transformers import DynamicCache
        except ImportError as exc:
            raise RuntimeError("Transformers is required for dynamic cache reconstruction") from exc
        if hasattr(DynamicCache, "from_legacy_cache"):
            return DynamicCache.from_legacy_cache(legacy)
        # Transformers 5 accepts populated layer data in its constructor.
        return DynamicCache(legacy, config=self.model.config)

    def _inputs(self, tokens: Sequence[int], prefix_length: int):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for Hugging Face inference") from exc
        if not tokens:
            raise ValueError("prefill needs at least one uncached token")
        input_ids = torch.tensor(tokens, device=self.device, dtype=torch.long).unsqueeze(0)
        total_length = prefix_length + len(tokens)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones((1, total_length), device=self.device, dtype=torch.long),
            # Explicit positions ensure cached blocks and suffix positions line up.
            "cache_position": torch.arange(prefix_length, total_length, device=self.device),
            "use_cache": True,
        }

    def prefill(self, suffix_tokens: Sequence[int], prefix_kv):
        """Run suffix prefill and retain the resulting cache for greedy decode."""
        self._prefix_length = int(prefix_kv.shape[-2])
        cache = self.make_cache(prefix_kv)
        with self._inference_context():
            outputs = self._forward(suffix_tokens, self._prefix_length, cache)
        self._cache = outputs.past_key_values
        return outputs.logits[0], self._cache

    def block_slice(self, cache, block_index: int, block_size: int):
        """Extract one newly-computed full block in the BlockPool storage layout."""
        if block_index < 0 or block_size <= 0:
            raise ValueError("block_index must be non-negative and block_size positive")
        legacy = self.cache_to_legacy(cache)
        start = self._prefix_length + block_index * block_size
        end = start + block_size
        if not legacy or legacy[0][0].shape[-2] < end:
            raise ValueError("cache does not contain the requested complete block")
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for KV block slicing") from exc
        layers = [torch.stack((key[0, :, start:end, :], value[0, :, start:end, :]), dim=0) for key, value in legacy]
        return torch.stack(layers, dim=0)

    def decode(self, first_token: int, max_new_tokens: int) -> list[int]:
        """Greedily generate remaining tokens after the already sampled first token.

        The returned list excludes ``first_token``.  Thus an engine call with
        ``max_new_tokens=1`` performs no additional forwards.
        """
        if max_new_tokens < 1:
            return []
        if self._cache is None:
            raise RuntimeError("decode called before prefill")
        generated: list[int] = []
        token = int(first_token)
        past_length = self._cache_length(self._cache)
        for _ in range(max_new_tokens - 1):
            with self._inference_context():
                outputs = self._forward([token], past_length, self._cache)
            self._cache = outputs.past_key_values
            past_length += 1
            token = int(outputs.logits[0, -1].argmax().item())
            generated.append(token)
        return generated

    def _cache_length(self, cache) -> int:
        if hasattr(cache, "get_seq_length"):
            return int(cache.get_seq_length())
        legacy = self.cache_to_legacy(cache)
        return 0 if not legacy else int(legacy[0][0].shape[-2])

    def _forward(self, tokens: Sequence[int], prefix_length: int, cache):
        """Call both current and pre-cache-position model forward signatures."""
        inputs = self._inputs(tokens, prefix_length)
        try:
            return self.model(**inputs, past_key_values=cache)
        except TypeError as exc:
            # Older Transformers architectures do not expose cache_position.
            # Do not mask unrelated TypeErrors raised inside model code.
            if "cache_position" not in str(exc):
                raise
            inputs.pop("cache_position")
            return self.model(**inputs, past_key_values=cache)

    @staticmethod
    def _inference_context():
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for Hugging Face inference") from exc
        return torch.inference_mode()
