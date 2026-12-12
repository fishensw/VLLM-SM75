# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in GreedyDual-Size (GDS) + Leaf-Last cached-block eviction for BlockPool.

Ported and adapted from PR #16 (FlashStates) onto vLLM 0.35's BlockPool:
- Default eviction remains vLLM's native LRU (`prefix_cache_eviction="lru"`).
- When `prefix_cache_eviction="gds"` is enabled, cached blocks in
  `BlockPool.free_block_queue` are ranked by GreedyDual-Size:
      score = stamp + cost.seconds(start_pos, end_pos) / size
  where `cost.seconds(a, b) = (b - a) * per_token + per_token_per_100k * (b^2 - a^2) / 2e5`.
- When `prefix_cache_leaf_last=True`, active session leaf blocks (blocks with no
  live child block in the prefix chain whose idle time is below
  `leaf_idle_seconds`) are assigned tier 1 and evicted only after all non-leaf
  or idle blocks (tier 0).
- `free_block_queue` remains the single source of truth for block allocation;
  before `get_new_blocks()` would evict cached blocks, this policy moves the
  lowest-scoring free cached blocks right behind any leading uncached blocks.
"""

from __future__ import annotations

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock


_HEAP_FACTOR = 4
_HEAP_SLACK = 1024
_TIER_INNER = 0
_TIER_LEAF = 1


@dataclass(frozen=True, slots=True)
class PrefillCostModel:
    """Seconds to prefill positions ``[a, b)``: linear + quadratic attention term."""

    per_token: float = 2.230e-5
    per_token_per_100k: float = 4.34e-6

    def seconds(self, a: int, b: int) -> float:
        if b <= a:
            return 0.0
        return (b - a) * self.per_token + self.per_token_per_100k * (
            b * b - a * a
        ) / 2e5


@dataclass(slots=True)
class _BlockMeta:
    block_id: int
    key: "BlockHashWithGroupId"
    parent_key: "BlockHashWithGroupId | None"
    start_pos: int
    end_pos: int
    gain: float
    stamp: float
    last_used_at: float
    version: int = 0
    in_heap: bool = False
    is_leaf_cached: bool = True


class BlockPoolGDSEvictionPolicy:
    """Cost-aware GDS + Leaf-Last eviction controller attached to a BlockPool."""

    def __init__(
        self,
        *,
        cost: PrefillCostModel | None = None,
        leaf_last: bool = False,
        leaf_idle_seconds: float | None = None,
        clock_fn=time.monotonic,
    ) -> None:
        self.cost = cost or PrefillCostModel()
        self.leaf_last = bool(leaf_last)
        self.leaf_idle_seconds = leaf_idle_seconds if self.leaf_last else None
        self._now = clock_fn
        self.clock: float = 0.0
        self._seq = itertools.count(1)
        self._meta: dict[int, _BlockMeta] = {}
        # parent key -> set of live child block_ids
        self._children: dict[BlockHashWithGroupId, set[int]] = {}
        # key -> set of live block_ids cached under that key (handles duplicates)
        self._key_to_blocks: dict[BlockHashWithGroupId, set[int]] = {}
        # Min-heap of ((tier, score), version, block_id)
        self._heap: list[tuple[tuple[int, float], int, int]] = []
        # (last_used_at, block_id) queue to demote idle leaves lazily.
        self._recent_leaves: deque[tuple[float, int]] = deque()
        # Telemetry counters
        self.num_gds_evictions: int = 0
        self.num_leaf_demotions: int = 0

    def _is_leaf_node(self, meta: _BlockMeta) -> bool:
        children = self._children.get(meta.key)
        return not children

    def _tier(self, meta: _BlockMeta, now: float) -> int:
        if not self.leaf_last:
            return _TIER_INNER
        if not self._is_leaf_node(meta):
            return _TIER_INNER
        if (
            self.leaf_idle_seconds is not None
            and (now - meta.last_used_at) >= self.leaf_idle_seconds
        ):
            return _TIER_INNER
        return _TIER_LEAF

    def _score_tuple(self, meta: _BlockMeta, now: float) -> tuple[int, float]:
        tier = self._tier(meta, now)
        meta.is_leaf_cached = tier == _TIER_LEAF
        return (tier, meta.stamp + meta.gain)

    def _push(self, meta: _BlockMeta, now: float) -> None:
        meta.version = next(self._seq)
        meta.in_heap = True
        score = self._score_tuple(meta, now)
        heapq.heappush(self._heap, (score, meta.version, meta.block_id))
        if self.leaf_idle_seconds is not None and score[0] == _TIER_LEAF:
            self._recent_leaves.append((meta.last_used_at, meta.block_id))

    def _demote_idle_leaves(self, pool: "BlockPool", now: float) -> None:
        if self.leaf_idle_seconds is None:
            return
        cutoff = now - self.leaf_idle_seconds
        while self._recent_leaves and self._recent_leaves[0][0] <= cutoff:
            ts, block_id = self._recent_leaves.popleft()
            meta = self._meta.get(block_id)
            if meta is None or meta.last_used_at != ts:
                continue
            blk = pool.blocks[block_id]
            if blk.ref_cnt == 0 and blk.block_hash is not None and meta.is_leaf_cached:
                self.num_leaf_demotions += 1
                self._push(meta, now)

    def _maybe_compact_heap(self, pool: "BlockPool") -> None:
        live = len(self._meta)
        if len(self._heap) <= _HEAP_FACTOR * max(live, 1) + _HEAP_SLACK:
            return
        now = self._now()
        rebuilt: list[tuple[tuple[int, float], int, int]] = []
        for meta in self._meta.values():
            blk = pool.blocks[meta.block_id]
            if meta.in_heap and blk.ref_cnt == 0 and blk.block_hash is not None:
                meta.version = next(self._seq)
                rebuilt.append((self._score_tuple(meta, now), meta.version, meta.block_id))
        heapq.heapify(rebuilt)
        self._heap = rebuilt

    def on_block_cached(
        self,
        pool: "BlockPool",
        block: "KVCacheBlock",
        key: "BlockHashWithGroupId",
        parent_key: "BlockHashWithGroupId | None",
        start_pos: int,
        end_pos: int,
    ) -> None:
        now = self._now()
        old = self._meta.get(block.block_id)
        if old is not None:
            self._unlink(old)

        gain = self.cost.seconds(start_pos, end_pos)
        meta = _BlockMeta(
            block_id=block.block_id,
            key=key,
            parent_key=parent_key,
            start_pos=start_pos,
            end_pos=end_pos,
            gain=gain,
            stamp=self.clock,
            last_used_at=now,
        )
        self._meta[block.block_id] = meta
        self._key_to_blocks.setdefault(key, set()).add(block.block_id)

        if parent_key is not None:
            siblings = self._children.setdefault(parent_key, set())
            was_empty = len(siblings) == 0
            siblings.add(block.block_id)
            if self.leaf_last and was_empty:
                # Parent gained its first child: demote any free parent block from leaf->inner.
                for pid in self._key_to_blocks.get(parent_key, ()):
                    pmeta = self._meta.get(pid)
                    if pmeta is not None and pmeta.in_heap and pmeta.is_leaf_cached:
                        pblk = pool.blocks[pid]
                        if pblk.ref_cnt == 0 and pblk.block_hash is not None:
                            self._push(pmeta, now)

        if block.ref_cnt == 0:
            self._push(meta, now)

    def on_blocks_touched(self, blocks: list["KVCacheBlock"]) -> None:
        now = self._now()
        for blk in blocks:
            meta = self._meta.get(blk.block_id)
            if meta is None:
                continue
            meta.stamp = self.clock
            meta.last_used_at = now
            meta.in_heap = False

    def on_blocks_freed(self, pool: "BlockPool", blocks: list["KVCacheBlock"]) -> None:
        now = self._now()
        for blk in blocks:
            meta = self._meta.get(blk.block_id)
            if meta is None:
                continue
            meta.stamp = self.clock
            meta.last_used_at = now
            self._push(meta, now)
        self._maybe_compact_heap(pool)

    def on_block_evicted(self, pool: "BlockPool", block: "KVCacheBlock") -> None:
        meta = self._meta.pop(block.block_id, None)
        if meta is None:
            return
        parent_key = meta.parent_key
        self._unlink(meta)
        if self.leaf_last and parent_key is not None and not self._children.get(parent_key):
            # Parent lost its last child -> becomes a leaf again (rank rises lazily on pop).
            now = self._now()
            for pid in self._key_to_blocks.get(parent_key, ()):
                pmeta = self._meta.get(pid)
                if pmeta is not None:
                    pmeta.is_leaf_cached = self._tier(pmeta, now) == _TIER_LEAF

    def _unlink(self, meta: _BlockMeta) -> None:
        key_set = self._key_to_blocks.get(meta.key)
        if key_set is not None:
            key_set.discard(meta.block_id)
            if not key_set:
                del self._key_to_blocks[meta.key]
        if meta.parent_key is not None:
            child_set = self._children.get(meta.parent_key)
            if child_set is not None:
                child_set.discard(meta.block_id)
                if not child_set:
                    del self._children[meta.parent_key]

    def reset(self) -> None:
        self.clock = 0.0
        self._meta.clear()
        self._children.clear()
        self._key_to_blocks.clear()
        self._heap.clear()
        self._recent_leaves.clear()

    def prepare_eviction(self, pool: "BlockPool", num_blocks: int) -> None:
        """Ensure the cached blocks about to be popped by `get_new_blocks`
        are chosen in GDS (+ Leaf-Last) order rather than plain LRU.
        """
        if num_blocks <= 0 or not self._heap:
            return

        # Fast path: enough leading uncached blocks cover this allocation.
        uncached = pool.get_num_uncached_free_blocks(num_blocks)
        needed = num_blocks - uncached
        if needed <= 0:
            return

        now = self._now()
        self._demote_idle_leaves(pool, now)

        chosen: list["KVCacheBlock"] = []
        chosen_ids: set[int] = set()
        while len(chosen) < needed and self._heap:
            score, ver, block_id = heapq.heappop(self._heap)
            meta = self._meta.get(block_id)
            if meta is None or meta.version != ver or not meta.in_heap:
                continue
            blk = pool.blocks[block_id]
            if blk.ref_cnt != 0 or blk.block_hash is None or blk.prev_free_block is None:
                meta.in_heap = False
                continue
            if block_id in chosen_ids:
                continue

            # Lazy upward re-scoring (e.g. parent became a leaf after child eviction).
            cur_score = self._score_tuple(meta, now)
            if cur_score > score:
                self._push(meta, now)
                continue

            meta.in_heap = False
            # Advance GDS clock on eviction (if leaf-last, only on leaf or when non-leaf rises).
            if not self.leaf_last or cur_score[0] == _TIER_LEAF:
                if cur_score[1] > self.clock:
                    self.clock = cur_score[1]
            elif cur_score[1] > self.clock:
                self.clock = cur_score[1]

            chosen.append(blk)
            chosen_ids.add(block_id)
            self.num_gds_evictions += 1

        if not chosen:
            return

        # Move chosen cached blocks right behind leading uncached blocks so
        # uncached blocks are still consumed first and chosen blocks next.
        for blk in chosen:
            pool.free_block_queue.remove(blk)
        pool.free_block_queue.insert_before_cached(chosen)
