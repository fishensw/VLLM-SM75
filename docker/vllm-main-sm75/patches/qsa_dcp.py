"""DCP localization helpers for QSA packed selections on vLLM v0.35.0."""
from __future__ import annotations

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_localize_packed_dcp_kernel(
    packed_indices_ptr,
    dst_indices_ptr,
    dst_counts_ptr,
    stride_src_row,
    stride_dst_row,
    num_rows,
    SELECTION_WIDTH: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK_W: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    if row >= num_rows:
        return

    src = packed_indices_ptr + row * stride_src_row
    valid_count = tl.load(src + SELECTION_WIDTH)
    columns = tl.arange(0, BLOCK_W)
    in_range = columns < SELECTION_WIDTH
    g = tl.load(src + columns, mask=in_range & (columns < valid_count), other=-1)

    owned = in_range & (columns < valid_count) & (g >= 0) & (((g // INTERLEAVE) % WORLD) == RANK)
    local = (g // (WORLD * INTERLEAVE)) * INTERLEAVE + (g % INTERLEAVE)

    dest = tl.cumsum(owned.to(tl.int32), axis=0) - 1
    kept = tl.sum(owned.to(tl.int32), axis=0)

    dst = dst_indices_ptr + row * stride_dst_row
    tl.store(dst + columns, -1, mask=in_range & (columns >= kept))
    tl.store(dst + dest, local, mask=owned)
    tl.store(dst_counts_ptr + row, kept)


def qsa_localize_packed_dcp_indices(
    packed_indices: torch.Tensor,
    dcp_world_size: int,
    dcp_rank: int,
    cp_kv_cache_interleave_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Localize QSA packed `[rows, selection_width + 1]` indices for this DCP rank."""
    assert packed_indices.ndim == 2 and packed_indices.shape[1] >= 2
    assert 0 <= dcp_rank < dcp_world_size
    assert cp_kv_cache_interleave_size > 0
    rows = packed_indices.shape[0]
    selection_width = packed_indices.shape[1] - 1
    out_indices = torch.empty(
        (rows, selection_width), dtype=torch.int32, device=packed_indices.device
    )
    out_counts = torch.empty(
        (rows,), dtype=torch.int32, device=packed_indices.device
    )
    if rows == 0:
        return out_indices, out_counts

    _qsa_localize_packed_dcp_kernel[(rows,)](
        packed_indices,
        out_indices,
        out_counts,
        packed_indices.stride(0),
        out_indices.stride(0),
        rows,
        SELECTION_WIDTH=selection_width,
        WORLD=dcp_world_size,
        RANK=dcp_rank,
        INTERLEAVE=cp_kv_cache_interleave_size,
        BLOCK_W=triton.next_power_of_2(max(selection_width, 1)),
    )
    return out_indices, out_counts


def warmup_qsa_localize_packed_dcp_indices(
    *,
    selection_width: int,
    dcp_world_size: int,
    dcp_rank: int,
    cp_kv_cache_interleave_size: int,
) -> None:
    if dcp_world_size <= 1:
        return
    packed_width = selection_width + 1
    _qsa_localize_packed_dcp_kernel.warmup(
        TritonWarmupTensor(torch.int32, shape=(16, packed_width)),
        TritonWarmupTensor(torch.int32, shape=(16, selection_width)),
        TritonWarmupTensor(torch.int32, shape=(16,)),
        packed_width,
        selection_width,
        16,
        SELECTION_WIDTH=selection_width,
        WORLD=dcp_world_size,
        RANK=dcp_rank,
        INTERLEAVE=cp_kv_cache_interleave_size,
        BLOCK_W=triton.next_power_of_2(max(selection_width, 1)),
        grid=(16,),
    )
