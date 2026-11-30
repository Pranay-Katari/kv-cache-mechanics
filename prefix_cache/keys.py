"""Stable, chained identities for cacheable full token blocks."""
import hashlib, struct
from collections.abc import Sequence

def block_keys(tokens: Sequence[int], block_size: int = 16) -> list[str]:
    if block_size <= 0: raise ValueError("block_size must be positive")
    previous, keys = b"\0" * 32, []
    for offset in range(0, len(tokens) // block_size * block_size, block_size):
        try: encoded = b"".join(struct.pack("!q", int(token)) for token in tokens[offset:offset + block_size])
        except (OverflowError, TypeError, ValueError) as exc: raise ValueError("tokens must be signed 64-bit integers") from exc
        previous = hashlib.sha256(previous + encoded).digest(); keys.append(previous.hex())
    return keys
