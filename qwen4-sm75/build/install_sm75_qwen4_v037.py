#!/usr/bin/env python3
"""Patch vllm-sm75:qwen4-v036 -> v037:
Wire AOT-compiled SM75 L2-cached global-memory `hisparse_resolve_sm75` CUDA kernel
into HiSparseRuntime so SM75 unlocks MTP k=3/4/5 (device_buffer_size=13056+) on 4x262K!
"""
import os
import py_compile

VLLM = "/usr/local/lib/python3.14/dist-packages/vllm"


def patch_file(rel_path: str, old: str, new: str, label: str):
    path = os.path.join(VLLM, rel_path)
    src = open(path, "r", encoding="utf-8").read()
    assert old in src, f"[{label}] target not found in {path}"
    assert src.count(old) == 1, f"[{label}] target matched {src.count(old)} times in {path}"
    out = src.replace(old, new, 1)
    open(path, "w", encoding="utf-8").write(out)
    py_compile.compile(path, doraise=True)
    print(f"PATCHED OK: {label} ({rel_path})")


# 1. Return bool from _check_residency_shared_memory: True => use SM75 L2-cached global-memory kernel
patch_file(
    "v1/hisparse/runtime.py",
    '''def _check_residency_shared_memory(
    device: torch.device, config: ResolvedHiSparseConfig
) -> None:
    """Reject a config whose residency resolver exceeds per-block shared memory."""
    # Minimum resolver layout: union hash keys and values (plus an empty slot),
    # per-chunk offsets, five counters, done bits, and the int16 compacted LRU.
    # The kernel uses remaining shared memory to lower the hash-table load.
    hot_size = config.device_buffer_size
    num_chunks = cdiv(hot_size, 32)
    required = 4 * (2 * (config.max_union_rows + 1) + 3 * num_chunks + 7) + 2 * hot_size
    device_index = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    available = get_max_shared_memory_bytes(device_index)
    if required > available:
        raise ValueError(
            "HiSparse residency resolution needs "
            f"{required} B of shared memory per block for "
            f"device_buffer_size={config.device_buffer_size} and "
            f"{config.max_union_rows} rows per request "
            "(decode query length x index_topk), but the device allows "
            f"{available} B. Lower device_buffer_size or num_speculative_tokens."
        )''',
    '''def _check_residency_shared_memory(
    device: torch.device, config: ResolvedHiSparseConfig
) -> bool:
    """Return True if SM75 L2-cached global-memory resolver is required."""
    hot_size = config.device_buffer_size
    num_chunks = cdiv(hot_size, 32)
    required = 4 * (2 * (config.max_union_rows + 1) + 3 * num_chunks + 7) + 2 * hot_size
    device_index = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    available = get_max_shared_memory_bytes(device_index)
    if required > available:
        try:
            import hisparse_resolve_sm75  # noqa: F401

            logger.info_once(
                "HiSparse SM75 L2-cached global-memory residency kernel enabled "
                "(required=%d B > %d B smem; device_buffer_size=%d, max_union=%d).",
                required,
                available,
                config.device_buffer_size,
                config.max_union_rows,
            )
            return True
        except ImportError:
            raise ValueError(
                "HiSparse residency resolution needs "
                f"{required} B of shared memory per block for "
                f"device_buffer_size={config.device_buffer_size} and "
                f"{config.max_union_rows} rows per request "
                "(decode query length x index_topk), but the device allows "
                f"{available} B. Lower device_buffer_size or num_speculative_tokens."
            ) from None
    return False''',
    "Patch 4a: _check_residency_shared_memory SM75 fallback",
)

# 2. Save self._use_sm75_resolver in HiSparseRuntime.__init__
patch_file(
    "v1/hisparse/runtime.py",
    '''        if self.device.type == "cuda":
            _check_residency_shared_memory(self.device, config)''',
    '''        self._use_sm75_resolver = False
        self._sm75_scratch: tuple[torch.Tensor, ...] | None = None
        if self.device.type == "cuda":
            self._use_sm75_resolver = _check_residency_shared_memory(
                self.device, config
            )''',
    "Patch 4b: HiSparseRuntime._use_sm75_resolver init",
)

# 3. Allocate tiny (~1.4 MB) CUDA-graph-safe L2-cached scratch right after self.hot_block_table = block_table
patch_file(
    "v1/hisparse/runtime.py",
    '''        self.hot_block_table = block_table''',
    '''        self.hot_block_table = block_table
        if self._use_sm75_resolver:
            n_reqs = int(block_table.shape[0])
            ht_cap = 1
            target_cap = max(self.max_union_rows * 2, 16)
            while ht_cap < target_cap:
                ht_cap <<= 1
            dev = self.device
            self._sm75_scratch = (
                torch.empty((n_reqs, ht_cap), dtype=torch.int32, device=dev),
                torch.empty((n_reqs, ht_cap), dtype=torch.int32, device=dev),
                torch.empty((n_reqs, self.max_union_rows), dtype=torch.int32, device=dev),
                torch.empty((n_reqs, self.region_stride), dtype=torch.uint8, device=dev),
                torch.empty((n_reqs, self.region_stride), dtype=torch.int16, device=dev),
                torch.empty((n_reqs, self.max_union_rows), dtype=torch.int16, device=dev),
            )''',
    "Patch 4c: Pre-allocate SM75 L2-cached scratch in bind_cache",
)

# 4. Dispatch to hisparse_resolve_sm75 in _resolve_residency
patch_file(
    "v1/hisparse/runtime.py",
    '''        self.cache_ops.hisparse_resolve_residency(
            host_cache,
            hot.cache,
            self.hot_block_table,
            topk_indices,
            device_topk_rows,
            group.device_global_indices,
            group.lru_slots,
            request_state_indices,
            self.region_stride,
            self.max_union_rows,
            group.swap_stats,
            physical_topk_indices,
            hot.attention_block_stride,
            req_id_per_token[:num_tokens].contiguous(),
            block_table,
            block_size,
            valid_topk_counts,
            swap_host_physical_rows,
            swap_device_physical_rows,
            swap_counts,
            resident.block_table if resident is not None else None,
            resident.view.block_size
            if resident is not None and resident.view is not None
            else 0,
            num_valid_rows,
        )''',
    '''        if self._use_sm75_resolver:
            import hisparse_resolve_sm75

            assert self._sm75_scratch is not None
            (
                g_ht_keys,
                g_ht_vals,
                g_miss_slots,
                g_hit_mask,
                g_lru_tmp,
                g_evicted,
            ) = self._sm75_scratch
            hisparse_resolve_sm75.hisparse_resolve_residency_sm75(
                self.hot_block_table,
                topk_indices,
                device_topk_rows,
                group.device_global_indices,
                group.lru_slots,
                request_state_indices,
                self.region_stride,
                self.max_union_rows,
                group.swap_stats,
                physical_topk_indices,
                hot.attention_block_stride,
                req_id_per_token[:num_tokens].contiguous(),
                block_table,
                block_size,
                valid_topk_counts,
                swap_host_physical_rows,
                swap_device_physical_rows,
                swap_counts,
                resident.block_table if resident is not None else None,
                resident.view.block_size
                if resident is not None and resident.view is not None
                else 0,
                num_valid_rows,
                g_ht_keys,
                g_ht_vals,
                g_miss_slots,
                g_hit_mask,
                g_lru_tmp,
                g_evicted,
            )
        else:
            self.cache_ops.hisparse_resolve_residency(
                host_cache,
                hot.cache,
                self.hot_block_table,
                topk_indices,
                device_topk_rows,
                group.device_global_indices,
                group.lru_slots,
                request_state_indices,
                self.region_stride,
                self.max_union_rows,
                group.swap_stats,
                physical_topk_indices,
                hot.attention_block_stride,
                req_id_per_token[:num_tokens].contiguous(),
                block_table,
                block_size,
                valid_topk_counts,
                swap_host_physical_rows,
                swap_device_physical_rows,
                swap_counts,
                resident.block_table if resident is not None else None,
                resident.view.block_size
                if resident is not None and resident.view is not None
                else 0,
                num_valid_rows,
            )''',
    "Patch 4d: Dispatch to hisparse_resolve_sm75 in _resolve_residency",
)

print("ALL v037 PATCHES APPLIED & BYTECODE-VERIFIED SUCCESSFULLY!")
