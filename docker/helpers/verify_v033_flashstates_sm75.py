#!/usr/bin/env python3
"""Static checks for the experimental vLLM 0.33/FlashStates SM75 image."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

import torch


def main() -> None:
    vllm_version = importlib.metadata.version("vllm").partition("+")[0]
    if vllm_version != "0.33.0":
        raise RuntimeError(f"expected vLLM 0.33.0, found {vllm_version}")
    if torch.version.cuda != "13.0":
        raise RuntimeError(f"expected CUDA 13.0 Torch runtime, found {torch.version.cuda}")
    extension = Path("/opt/vllm-sm75/extensions/flash_qla_sm75_gdn.so")
    if not extension.is_file() or extension.stat().st_size == 0:
        raise RuntimeError(f"missing FlashQLA extension: {extension}")
    import vllm

    print(f"vLLM {vllm.__version__}; torch {torch.__version__}; CUDA {torch.version.cuda}")


if __name__ == "__main__":
    main()
