"""Opt-in metadata preparation for SM75 dense Qwen3.5/27B weight formats.

A1 stages non-speculative B1 graph metadata into the original fixed buffers.
A2 separately omits FLA chunk metadata unused by the active FlashQLA backend.
No arithmetic kernel, weights, recurrent state, or scheduling policy changes.
With both flags off, importing/installing this module does not import Torch.
"""

from dataclasses import dataclass
import functools
import json
import os


SUPPORTED_MODEL_TYPES = frozenset(("qwen3_5", "qwen3_5_text"))
_INSTALLED = False


@dataclass(frozen=True)
class Options:
    decode_stage: bool = False
    skip_unused_chunks: bool = False
    diagnostics: bool = False
    verify: bool = False

    @classmethod
    def from_env(cls):
        return cls(
            decode_stage=os.environ.get("SM75_GDN_DECODE_STAGE", "0") == "1",
            skip_unused_chunks=os.environ.get("SM75_GDN_SKIP_UNUSED_CHUNKS", "0") == "1",
            diagnostics=os.environ.get("SM75_GDN_COMMON_DIAGNOSTICS", "0") == "1",
            verify=os.environ.get("SM75_GDN_COMMON_VERIFY", "0") == "1",
        )


def builder_reason(builder):
    """Static admission: V2 dense Qwen family, not the Flash Next model."""
    cfg = builder.vllm_config
    if not getattr(cfg, "use_v2_model_runner", False):
        return "runner"
    if getattr(cfg.model_config.hf_text_config, "model_type", None) not in SUPPORTED_MODEL_TYPES:
        return "model"
    # VllmConfig holds the actual activation dtype. The HF default may be BF16.
    if str(cfg.model_config.dtype) != "torch.float16":
        return "activation_dtype"
    if getattr(cfg.parallel_config, "decode_context_parallel_size", 1) != 1:
        return "dcp"
    if getattr(cfg.parallel_config, "prefill_context_parallel_size", 1) != 1:
        return "pcp"
    return None


def decode_reason(builder, m, common_prefix_len=0):
    """No GPU scalar reads; all rejected cases retain the original builder."""
    if common_prefix_len != 0:
        return "common_prefix"
    if builder.use_spec_decode or builder.num_spec != 0:
        return "speculative"
    if not builder.use_full_cuda_graph or builder.decode_cudagraph_max_bs < 1:
        return "graph"
    if m.num_reqs != 1 or m.num_actual_tokens != 1 or m.max_query_len != 1:
        return "shape"
    table, seq, query = m.block_table_tensor, m.seq_lens, m.query_start_loc
    state_out = builder.non_spec_state_indices_tensor
    query_out = builder.non_spec_query_start_loc
    tensors = (table, seq, query, state_out, query_out)
    if not all(t.is_cuda for t in tensors):
        return "device"
    if any(t.device != state_out.device for t in tensors):
        return "device"
    if table.ndim != 2 or table.shape[0] != 1 or table.shape[1] < 1:
        return "table_shape"
    if table.stride(1) != 1:
        return "table_stride"
    if seq.ndim != 1 or seq.numel() != 1 or seq.stride(0) != 1:
        return "seq_shape"
    if query.ndim != 1 or query.numel() != 2 or query.stride(0) != 1:
        return "query_shape"
    if state_out.ndim != 1 or state_out.numel() < 1 or state_out.stride(0) != 1:
        return "state_buffer"
    if query_out.ndim != 1 or query_out.numel() < 2 or query_out.stride(0) != 1:
        return "query_buffer"
    if any(str(t.dtype) != "torch.int32" for t in (table, query, state_out, query_out)):
        return "dtype"
    if str(seq.dtype) not in ("torch.int32", "torch.int64"):
        return "dtype"
    mode = builder.vllm_config.cache_config.mamba_cache_mode
    if mode not in ("all", "none", "align"):
        return "cache_mode"
    if builder.kv_cache_spec.block_size <= 0:
        return "block_size"
    if mode == "align":
        # Only use the CPU bound to ensure a valid table extent. The device
        # kernel reads seq_lens to select the exact current state column.
        last = max((m.max_seq_len - 1) // builder.kv_cache_spec.block_size, 0)
        if last >= table.shape[1]:
            return "table_bound"
    return None


def _default_emit(marker, payload):
    print(marker + " " + json.dumps(payload, sort_keys=True), flush=True)


def _rank(torch_module):
    if torch_module.distributed.is_initialized():
        return torch_module.distributed.get_rank()
    return int(os.environ.get("RANK", "0"))


def _identity(builder, rank):
    cfg = builder.vllm_config
    return {
        "schema": 1, "pid": os.getpid(), "rank": rank,
        "model_type": getattr(cfg.model_config.hf_text_config, "model_type", None),
        "quantization": str(getattr(cfg.model_config, "quantization", None)),
        "layer_names": list(getattr(builder, "layer_names", ())),
        "cache_mode": cfg.cache_config.mamba_cache_mode,
    }


def _state(builder, options, rank, emit):
    state = getattr(builder, "_sm75_common_gdn_state", None)
    if state is None:
        # Worker modules may import before distributed initialization. Resolve
        # the diagnostic rank once, when this builder first prepares metadata.
        rank = rank() if callable(rank) else rank
        reason = builder_reason(builder)
        state = {
            **_identity(builder, rank), "eligible": reason is None, "reason": reason,
            "calls": 0, "decode_hits": 0, "capture_hits": 0, "runtime_hits": 0,
            "fallback_calls": 0, "chunk_skips": 0, "chunk_fallbacks": 0,
            "oracle_count": 0, "errors": 0, "last_fallback": None,
            "buffer_reuses": 0, "pointers": None,
        }
        builder._sm75_common_gdn_state = state
        emit("SM75_GDN_COMMON_INIT", {
            **_identity(builder, rank), "eligible": reason is None, "reason": reason,
            "decode_stage": options.decode_stage,
            "skip_unused_chunks": options.skip_unused_chunks,
        })
    return state


def _report(state, options, emit, force=False):
    if options.diagnostics and (force or state["calls"] == 1 or state["calls"] % 128 == 0):
        emit("SM75_GDN_COMMON_STATS", dict(state))


def _metadata(builder, metadata_class):
    return metadata_class(
        num_prefills=0, num_prefill_tokens=0, num_decodes=1, num_decode_tokens=1,
        num_spec_decodes=0, num_spec_decode_tokens=0, num_actual_tokens=1,
        non_spec_state_indices_tensor=builder.non_spec_state_indices_tensor[:1],
        non_spec_query_start_loc=builder.non_spec_query_start_loc[:2],
    )


def patch_builder_class(cls, metadata_class, torch_module, stage, options,
                        *, rank=0, emit=_default_emit):
    """Inject dependencies so CPU contracts do not need Torch or a CUDA device."""
    if not (options.decode_stage or options.skip_unused_chunks):
        return False
    if getattr(cls, "_sm75_common_gdn_installed", False):
        return False
    original_build = cls.build
    original_capture = cls.build_for_cudagraph_capture
    original_chunk = cls._build_chunk_metadata

    @functools.wraps(original_build)
    def build(self, common_prefix_len, common_attn_metadata,
              num_accepted_tokens=None, num_decode_draft_tokens_cpu=None,
              fast_build=False):
        state = _state(self, options, rank, emit)
        state["calls"] += 1
        reason = state["reason"]
        if reason is None and options.decode_stage:
            reason = decode_reason(self, common_attn_metadata, common_prefix_len)
        elif reason is None:
            reason = "decode_disabled"
        if reason is not None:
            state["fallback_calls"] += 1
            state["last_fallback"] = reason
            result = original_build(self, common_prefix_len, common_attn_metadata,
                                    num_accepted_tokens, num_decode_draft_tokens_cpu,
                                    fast_build)
            _report(state, options, emit)
            return result

        capturing = bool(getattr(self, "_sm75_common_capture_depth", 0))
        verify = options.verify and not capturing and state["oracle_count"] == 0
        if verify and torch_module.cuda.is_current_stream_capturing():
            verify = False  # Never put a CPU oracle synchronization in a graph.
        try:
            pointers = [self.non_spec_state_indices_tensor.data_ptr(),
                        self.non_spec_query_start_loc.data_ptr()]
            if state["pointers"] is None:
                state["pointers"] = pointers
            elif pointers != state["pointers"]:
                raise RuntimeError("GDN graph metadata buffers were replaced")
            else:
                state["buffer_reuses"] += 1
            expected = None
            if verify:
                reference = original_build(self, common_prefix_len, common_attn_metadata,
                                           num_accepted_tokens, num_decode_draft_tokens_cpu,
                                           fast_build)
                expected = (reference.non_spec_state_indices_tensor.clone(),
                            reference.non_spec_query_start_loc.clone())
            stage(self, common_attn_metadata)
            result = _metadata(self, metadata_class)
            if expected is not None:
                state_equal = torch_module.equal(expected[0], result.non_spec_state_indices_tensor)
                query_equal = torch_module.equal(expected[1], result.non_spec_query_start_loc)
                if not (state_equal and query_equal):
                    raise RuntimeError("GDN integer metadata oracle mismatch")
                state["oracle_count"] += 1
                emit("SM75_GDN_COMMON_ORACLE", {
                    **_identity(self, state["rank"]), "passed": True,
                    "state_equal": True, "query_equal": True,
                    "oracle_count": state["oracle_count"],
                })
            state["decode_hits"] += 1
            state["capture_hits" if capturing else "runtime_hits"] += 1
            _report(state, options, emit)
            return result
        except Exception:
            state["errors"] += 1
            _report(state, options, emit, force=True)
            raise

    @functools.wraps(original_capture)
    def capture(self, *args, **kwargs):
        depth = getattr(self, "_sm75_common_capture_depth", 0)
        self._sm75_common_capture_depth = depth + 1
        try:
            return original_capture(self, *args, **kwargs)
        finally:
            self._sm75_common_capture_depth = depth

    @functools.wraps(original_chunk)
    def chunk(self, *args, **kwargs):
        state = _state(self, options, rank, emit)
        if (state["eligible"] and options.skip_unused_chunks
                and self.gdn_prefill_backend == "flashqla_sm75"):
            # forward_flashqla_sm75 does not read these arrays. Its runtime
            # unsupported-tensor fallback accepts None; original FLA prepares
            # chunk indices/offsets on demand. Do not skip any other backend.
            state["chunk_skips"] += 1
            return None, None
        state["chunk_fallbacks"] += 1
        return original_chunk(self, *args, **kwargs)

    cls.build = build
    if options.decode_stage:
        cls.build_for_cudagraph_capture = capture
    if options.skip_unused_chunks:
        cls._build_chunk_metadata = chunk
    cls._sm75_common_gdn_installed = True
    return True


def install():
    global _INSTALLED
    options = Options.from_env()
    if _INSTALLED or not (options.decode_stage or options.skip_unused_chunks):
        return False
    import torch
    from vllm.platforms import current_platform
    if not current_platform.is_device_capability(75):
        return False
    from vllm.v1.attention.backends.gdn_attn import (
        GDNAttentionMetadata, GDNAttentionMetadataBuilder,
    )
    from sm75_gdn_kernels import stage_non_spec_b1
    _INSTALLED = patch_builder_class(
        GDNAttentionMetadataBuilder, GDNAttentionMetadata, torch,
        stage_non_spec_b1, options, rank=lambda: _rank(torch),
    )
    return _INSTALLED
