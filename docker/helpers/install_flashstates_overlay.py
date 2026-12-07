#!/usr/bin/env python3
"""Install the reviewed FlashStates vLLM overlay over a v0.33.0 image."""

from __future__ import annotations

import importlib.metadata
import shutil
from pathlib import Path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()

    version = importlib.metadata.version("vllm").partition("+")[0]
    if version != "0.33.0":
        raise RuntimeError(
            f"FlashStates overlay requires vLLM 0.33.0; found {version}."
        )

    import vllm

    package_root = Path(vllm.__file__).resolve().parent
    source_root = args.source.resolve()
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        status, separator, path = line.partition("\t")
        if not separator:
            status, separator, path = line.partition(" ")
        if status not in {"A", "M"} or not path:
            raise RuntimeError(f"unsupported FlashStates manifest line: {line!r}")
        relative = path.removeprefix("vllm/")
        source = source_root / relative
        destination = package_root / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    print(package_root)


if __name__ == "__main__":
    main()
