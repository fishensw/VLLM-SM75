#!/usr/bin/env python3
"""Install the SM75 overlay rebased onto vLLM 0.33.0."""

from __future__ import annotations

import importlib.metadata
import shutil
from pathlib import Path


FILES = tuple(
    line
    for line in """
device_allocator/disk_snapshot.py
device_allocator/disk_sleep.py
config/model.py
envs_sm75.py
v1/core/sched/scheduler_sm75.py
config/compilation.py
engine/arg_utils.py
entrypoints/serve/utils/api_utils.py
entrypoints/serve/instrumentator/metrics.py
entrypoints/serve/instrumentator/request_timing.py
entrypoints/serve/instrumentator/monitor.py
entrypoints/serve/instrumentator/dashboard.html
distributed/kv_transfer/kv_connector/v1/base.py
model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py
model_executor/layers/quantization/kv_cache.py
model_executor/layers/quantization/utils/marlin_utils_fp8.py
model_executor/layers/quantization/utils/firefly.py
model_executor/layers/quantization/utils/firefly.cu
distributed/device_communicators/firefly_allreduce.py
distributed/device_communicators/firefly_allreduce.cu
distributed/device_communicators/cuda_communicator.py
model_executor/kernels/linear/mixed_precision/marlin.py
model_executor/kernels/linear/scaled_mm/marlin.py
model_executor/kernels/linear/scaled_mm/cutlass.py
model_executor/kernels/linear/scaled_mm/humming.py
v1/attention/backends/flashinfer.py
v1/attention/backends/gdn_attn.py
v1/engine/auto_sleep.py
v1/engine/core.py
v1/engine/async_llm.py
v1/engine/core_client.py
""".splitlines()
    if line.strip()
)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("overlay", type=Path)
    args = parser.parse_args()

    version = importlib.metadata.version("vllm").partition("+")[0]
    if version != "0.33.0":
        raise RuntimeError(f"SM75 v0.33 overlay requires vLLM 0.33.0; found {version}.")

    import vllm

    package_root = Path(vllm.__file__).resolve().parent
    source_root = args.overlay.resolve()
    for relative in FILES:
        source = source_root / relative
        destination = package_root / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    # vLLM 0.33 asks each worker for speculative draft attention layers when
    # constructing the shared KV cache groups. The older SM75 worker patch
    # predates that hook, so expose the DFlash speculator's layer names here.
    worker_file = package_root / "v1/worker/gpu_worker.py"
    worker_text = worker_file.read_text(encoding="utf-8")
    method = (
        "    def get_draft_attn_layer_names(self) -> list[str]:\n"
        '        """Report draft attention layers for KV-cache grouping."""\n'
        '        speculator = getattr(self.model_runner, "speculator", None)\n'
        '        return sorted(getattr(speculator, "draft_attn_layer_names", ()))\n\n'
    )
    if "def get_draft_attn_layer_names(" not in worker_text:
        anchor = (
            "    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:\n"
            "        return self.model_runner.get_kv_cache_spec()\n"
        )
        if anchor not in worker_text:
            raise RuntimeError(
                "vLLM 0.33 Worker API changed: cannot install DFlash cache-group hook"
            )
        worker_file.write_text(
            worker_text.replace(anchor, method + anchor, 1), encoding="utf-8"
        )

    worker_text = worker_file.read_text(encoding="utf-8")
    if "def get_draft_attn_layer_names(" not in worker_text:
        raise RuntimeError("DFlash worker compatibility hook was not installed")

    backend_file = package_root / "device_allocator/sleep_mode_backend.py"
    registration = (
        '\nSleepModeBackendFactory.register_backend(\n'
        '    "disk", "vllm.device_allocator.disk_sleep", "DiskSleepBackend",\n'
        ')\n'
    )
    backend_text = backend_file.read_text(encoding="utf-8")
    if '"vllm.device_allocator.disk_sleep"' not in backend_text:
        backend_file.write_text(backend_text + registration, encoding="utf-8")

    envs_file = package_root / "envs.py"
    envs_hook = (
        "\n# vllm-sm75 overlay: inject SM75 extension envs (idempotent).\n"
        "import vllm.envs_sm75\n"
        "vllm.envs_sm75.apply()\n"
    )
    envs_text = envs_file.read_text(encoding="utf-8")
    if "vllm.envs_sm75.apply()" not in envs_text:
        envs_file.write_text(envs_text + envs_hook, encoding="utf-8")

    third_party_source = source_root / "third_party/flash_qla_sm75"
    third_party_destination = package_root / "third_party/flash_qla_sm75"
    if not third_party_source.is_dir():
        raise FileNotFoundError(third_party_source)
    shutil.copytree(third_party_source, third_party_destination, dirs_exist_ok=True)
    print(package_root)


if __name__ == "__main__":
    main()
