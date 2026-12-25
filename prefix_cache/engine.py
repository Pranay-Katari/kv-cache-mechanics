"""Block-pool and policy integration; model operations are injected callbacks."""
from collections.abc import Callable, Sequence

from .keys import block_keys

class BlockPool:
    """Preallocated [slot, layer, KV, head, token, dim] tensor storage."""
    def __init__(self, n_blocks, layers, kv_heads, block_size, head_dim, *, dtype=None, device=None):
        if n_blocks <= 0: raise ValueError("n_blocks must be positive")
        try: import torch
        except ImportError as exc: raise RuntimeError("BlockPool requires PyTorch") from exc
        self.n_blocks = n_blocks
        self.data = torch.empty(n_blocks, layers, 2, kv_heads, block_size, head_dim, dtype=dtype, device=device)
    @classmethod
    def from_model(cls, model, n_blocks: int, block_size: int = 16, *, device=None):
        """Allocate a pool from a decoder-only HF model's KV geometry.

        Grouped-query models expose ``num_key_value_heads``; standard
        multi-head attention falls back to ``num_attention_heads``.
        """
        config = model.config
        layers = getattr(config, "num_hidden_layers", getattr(config, "n_layer", None))
        heads = getattr(config, "num_key_value_heads", None) or getattr(config, "num_attention_heads", getattr(config, "n_head", None))
        hidden = getattr(config, "hidden_size", getattr(config, "n_embd", None))
        attention_heads = getattr(config, "num_attention_heads", getattr(config, "n_head", None))
        if None in (layers, heads, hidden, attention_heads) or hidden % attention_heads:
            raise ValueError("model config must provide valid layer, head, and hidden-size fields")
        if device is None:
            try: device = model.device
            except AttributeError: device = next(model.parameters()).device
        return cls(n_blocks, layers, heads, block_size, hidden // attention_heads, dtype=model.dtype, device=device)
    def gather(self, slots: Sequence[int]):
        import torch
        if not slots:
            _, layers, kv, heads, _, dim = self.data.shape
            return self.data.new_empty((layers, kv, heads, 0, dim))
        selected = self.data[torch.as_tensor(slots, dtype=torch.long, device=self.data.device)]
        n, layers, _, heads, block, dim = selected.shape
        return selected.permute(1, 2, 3, 0, 4, 5).reshape(layers, 2, heads, n * block, dim)
    def write(self, slot: int, block_kv): self.data[slot].copy_(block_kv)

class PrefixCacheEngine:
    """Batch-one coordinator. Prefill gets (suffix_tokens, gathered_prefix_kv)."""
    def __init__(self, pool: BlockPool, policy, prefill: Callable, decode: Callable, block_slice: Callable, block_size: int = 16):
        if pool.n_blocks != policy.capacity: raise ValueError("policy capacity must equal pool slots")
        self.pool, self.policy, self.prefill = pool, policy, prefill
        self.decode, self.block_slice, self.block_size = decode, block_slice, block_size
        self.slot_of, self.free = {}, list(range(pool.n_blocks))
    def serve(self, tokens: Sequence[int], max_new_tokens: int, *, on_first_token=None):
        if not tokens or max_new_tokens < 1:
            raise ValueError("a nonempty prompt and at least one output token are required")
        keys = block_keys(tokens, self.block_size); hits = 0
        while hits < len(keys) and self.policy.contains(keys[hits]): hits += 1
        pinned = set(keys[:hits])
        for key in keys[:hits]: self.policy.access(key, pinned)
        # A KV cache has no logits for an entirely cached prompt.  Recompute
        # its final block in that case, using the preceding cached blocks, so
        # the adapter can produce the first token without storing logits in
        # every pool slot. Policy hit accounting remains unchanged.
        kv_hits = hits if hits * self.block_size < len(tokens) else max(0, hits - 1)
        prefix = self.pool.gather([self.slot_of[key] for key in keys[:kv_hits]])
        logits, new_kv = self.prefill(tokens[kv_hits * self.block_size:], prefix)
        first_token = int(logits[-1].argmax().item())  # intentional TTFT synchronization point
        if on_first_token is not None: on_first_token(kv_hits * self.block_size)
        for index, key in enumerate(keys[hits:]):
            hit, evicted = self.policy.access(key, pinned)
            for victim in evicted: self.free.append(self.slot_of.pop(victim))
            if not hit:
                if not self.free: raise AssertionError("policy eviction did not release a pool slot")
                slot = self.free.pop(); self.pool.write(slot, self.block_slice(new_kv, index, self.block_size)); self.slot_of[key] = slot
            pinned.add(key)
        return first_token, self.decode(first_token, max_new_tokens), hits
