# SPDX-License-Identifier: Apache-2.0
"""Bounded SM75 acceptance diagnostics and per-pool sizing."""
import copy
import json
import os
from pathlib import Path

import torch

REPORT = os.getenv("SM75_KV_REPORT_DIR")
PROBE = os.getenv("SM75_NVFP4_PROBE") == "1"
_seen = set()


def active(cfg):
    return (cfg.cache_config.cache_dtype == "nvfp4" and
            cfg.model_config.architecture in {"Qwen4MoeForConditionalGeneration",
                                               "Qwen4ExpForConditionalGeneration"})


def write(name, body):
    if REPORT:
        dest = Path(REPORT) / (name + ".json")
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, indent=2) + "\n")
        tmp.replace(dest)


def pool_report(cfg, pools, budgets, native_max):
    # BLNHC has a single device block pool shared across the hybrid groups.
    trial = copy.copy(cfg)
    trial.model_config = copy.copy(cfg.model_config)
    cap = min(native_max, int(cfg.model_config.hf_text_config.max_position_embeddings))
    for rank, (pool, budget) in enumerate(zip(pools, budgets)):
        groups = [g for g in pool.kv_cache_groups if not g.host_resident]
        usable = pool.num_blocks - 1
        stride = max(t.block_stride for t in pool.kv_cache_tensors)
        entries = []
        for group in groups:
            layers = []
            for name, spec in group.kv_cache_specs.items():
                size = spec.page_size_bytes
                layers.append(dict(name=name, dtype=str(getattr(spec, "dtype", getattr(spec, "dtypes", None))),
                                   page=size, payload=getattr(spec, "real_page_size_bytes", size),
                                   spec=type(spec).__name__, block=spec.block_size))
            entries.append(dict(manager=group.manager_cls.__name__, dcp=group.dcp_sharded,
                                block=group.block_size, page=group.page_size_bytes, layers=layers))

        def needs(length):
            trial.model_config.max_model_len = length
            return [g.max_allocated_blocks_per_request(trial) for g in groups]

        def limit(count):
            left, right = 0, cap
            while left < right:
                mid = (left + right + 1) // 2
                if count * sum(needs(mid)) <= usable:
                    left = mid
                else:
                    right = mid - 1
            blocks = needs(left)
            slack = usable - count * sum(blocks)
            after = None if left == cap else count * sum(needs(left + 1)) - usable
            assert left > 0 and slack >= 0 and (after is None or after > 0)
            return dict(tokens=left, blocks=blocks, free_blocks=slack, next_deficit=after)

        write(f"pool-{rank}", dict(rank=rank, budget=budget, native_max=cap,
              engine_limit=cfg.model_config.max_model_len, blocks=pool.num_blocks,
              stride=stride, groups=entries, one=limit(1), two=limit(2)))


def check_views(cfg, caches, pool):
    from vllm.distributed.parallel_state import get_dcp_group, get_tp_group
    rank = get_tp_group().rank_in_group
    peers = list(get_dcp_group().ranks)
    if sorted(peers) != [rank // 2 * 2, rank // 2 * 2 + 1]:
        raise RuntimeError(f"Invalid DCP KV head group {peers}")
    rows = {}
    for group in pool.kv_cache_groups:
        for name, spec in group.kv_cache_specs.items():
            val = caches.get(name)
            if not isinstance(val, torch.Tensor):
                continue
            if getattr(getattr(spec, "kv_quant_mode", None), "is_nvfp4", False):
                if val.dtype != torch.uint8 or val.shape[-1] != 288 or val.stride(-1) != 1:
                    raise RuntimeError(f"Invalid NVFP4 view {name}: {val.shape} {val.dtype}")
                kind = "main"
            elif "indexer" in name:
                kind = "indexer"
            else:
                kind = "state" if val.dtype == torch.int8 else "draft"
            if kind == "indexer" and val.dtype != torch.float16:
                raise RuntimeError(f"Invalid FP16 indexer {name}")
            rows[name] = dict(kind=kind, shape=list(val.shape), stride=list(val.stride()),
                              dtype=str(val.dtype), page=spec.page_size_bytes)
    if sum(x["kind"] == "main" for x in rows.values()) != 10:
        raise RuntimeError("Expected all ten compressed QSA owners")
    index = [x for x in rows.values() if x["kind"] == "indexer"]
    draft = [x for x in rows.values() if x["kind"] == "draft"]
    if len(index) != 20 or len(draft) != 5 or any(x["dtype"] != "torch.float16" for x in draft):
        raise RuntimeError("Unexpected indexer or DFlash2 KV group")
    write(f"views-{rank}", dict(rank=rank, dcp=peers, head=rank // 2, layers=rows))


def replay(graph, desc):
    # The probe is armed by the acceptance client only after startup.
    from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_sm75 import counters
    dev = torch.cuda.current_device()
    n = desc.num_tokens
    key = (dev, n)
    if key in _seen or not REPORT or not (Path(REPORT) / "arm").is_file():
        graph.replay()
        return
    _seen.add(key)
    counts = counters(torch.device("cuda", dev))
    prior = counts.tolist()
    counts.zero_()
    torch.cuda.synchronize()
    prof = None
    if os.getenv("SM75_TRACE_CUDA") == "1":
        from torch.profiler import profile, ProfilerActivity
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                       record_shapes=False, with_stack=False)
        prof.start()
    graph.replay()
    torch.cuda.synchronize()
    result = counts.tolist()
    if prof is not None:
        prof.stop()
        prof.export_chrome_trace(str(Path(REPORT) / f"trace-{dev}-{n}.json"))
    write(f"graph-{dev}-{n}", dict(device=dev, tokens=n, before=prior,
                                   writes=result[0], reads=result[1], gather=result[2]))
