"""Kalypso explicit pinning: keep a finished request's KV in the radix cache.

A request that arrives with ``pinned=True`` is handled normally until it
finishes. At release time the checkpoint has moved the request's tree lock onto
the leaf that now holds its whole prompt+output prefix; ``release_kv_cache``
hands that lock to this registry instead of releasing it. Locked nodes and
their ancestors never enter the eviction heap, so the prefix stays cached until
an unpin control request (``KalypsoPinControlReqInput``) releases the lock.

One registry lives on the tree cache of each scheduler rank
(``BasePrefixCache.kalypso_pins``). All ranks see the same requests and control
messages in the same order, so their registries stay in sync, which the unified
cache's rank-consensus checks on lock release rely on.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional


class KalypsoPinRegistry:
    def __init__(self) -> None:
        # rid -> {"lock": TreeLock, "tokens": int, "pinned_at": float}
        self._pins: Dict[str, Dict[str, Any]] = {}

    def pin(self, tree_cache, rid: str, lock: Any, tokens: int) -> None:
        previous = self._pins.pop(rid, None)
        if previous is not None:
            # A rid released twice would otherwise leak its first lock.
            tree_cache.unlock(previous["lock"])
        self._pins[rid] = {
            "lock": lock,
            "tokens": int(tokens),
            "pinned_at": time.time(),
        }

    def unpin(self, tree_cache, rids: Optional[List[str]]) -> List[str]:
        """Release the locks of ``rids`` (all pinned requests when None).
        Unknown or already released rids are ignored."""
        if rids is None:
            rids = list(self._pins)
        released: List[str] = []
        for rid in rids:
            entry = self._pins.pop(rid, None)
            if entry is None:
                continue
            tree_cache.unlock(entry["lock"])
            released.append(rid)
        return released

    def list(self) -> List[Dict[str, Any]]:
        return [
            {
                "request_id": rid,
                "pinned_tokens": entry["tokens"],
                "pinned_at": entry["pinned_at"],
            }
            for rid, entry in sorted(
                self._pins.items(), key=lambda item: item[1]["pinned_at"]
            )
        ]

    def total_tokens(self) -> int:
        return sum(entry["tokens"] for entry in self._pins.values())

    def clear(self) -> None:
        """Drop every pin without touching the tree; used when the cache is reset."""
        self._pins.clear()

    def __len__(self) -> int:
        return len(self._pins)


def kalypso_kv_state(
    *,
    capacity: int,
    available: int,
    evictable: int,
    protected: int,
    pinned_tokens: int,
    waiting: int,
    running: int,
) -> Dict[str, Any]:
    """Scheduler KV state for Kalypso's stuck monitor, all counts in tokens."""
    used = capacity - (available + evictable)
    usage = used / capacity if capacity else 0.0
    return {
        "running": running,
        "waiting": waiting,
        "max_total_num_tokens": capacity,
        "available_tokens": available,
        "evictable_tokens": evictable,
        "protected_tokens": protected,
        "pinned_tokens": pinned_tokens,
        "kv_cache_usage": usage,
        # Same rule as Kalypso's vLLM fork: queued work while the cache is full.
        "is_stuck": waiting > 0 and usage >= 0.99,
    }
