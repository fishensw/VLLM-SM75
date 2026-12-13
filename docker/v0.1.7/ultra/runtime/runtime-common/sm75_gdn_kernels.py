"""Integer-only metadata staging; the GDN arithmetic is unchanged."""

from vllm.triton_utils import tl, triton


@triton.jit
def _stage_non_spec_b1(
    TABLE, SEQ, QUERY, STATE_OUT, QUERY_OUT,
    BLOCK_SIZE: tl.constexpr, ALIGN: tl.constexpr,
):
    column = tl.full((), 0, tl.int32)
    if ALIGN:
        # Same column as mamba_get_block_table_tensor, including zero-length
        # capture rows. GPU seq_lens is authoritative, not its CPU upper bound.
        column = tl.maximum((tl.load(SEQ) - 1) // BLOCK_SIZE, 0)
    tl.store(STATE_OUT, tl.load(TABLE + column))
    offsets = tl.arange(0, 2)
    tl.store(QUERY_OUT + offsets, tl.load(QUERY + offsets))


def stage_non_spec_b1(builder, metadata):
    _stage_non_spec_b1[(1,)](
        metadata.block_table_tensor, metadata.seq_lens, metadata.query_start_loc,
        builder.non_spec_state_indices_tensor, builder.non_spec_query_start_loc,
        builder.kv_cache_spec.block_size,
        builder.vllm_config.cache_config.mamba_cache_mode == "align",
        num_warps=1,
    )
