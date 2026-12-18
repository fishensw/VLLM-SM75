#!/usr/bin/env python3
"""Stage minimal, self-contained Docker build context and build vLLM-SM75 v0.1.8 Standard or Ultra."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ULTRA = HERE / "ultra"
BINARY_SUFFIXES = {".png", ".ico"}

DEFAULT_BASE = {"standard": "vllm-sm75:v0.1.7", "ultra": "vllm-sm75:v0.1.8-beta2"}
DEFAULT_TAG = {"standard": "vllm-sm75:v0.1.8-beta2", "ultra": "vllm-sm75:v0.1.8-ultra-beta2"}


def stage(folder: Path, edition: str) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("Select an empty context directory")

    def add(src: Path, dest: str) -> None:
        if not src.is_file() or src.is_symlink():
            raise ValueError(f"Missing input or symlink: {src}")
        target = folder / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)

    def add_tree(root: Path, prefix: str) -> None:
        for f in sorted((p for p in root.rglob("*") if p.is_file()),
                        key=lambda p: p.relative_to(root).as_posix().encode("utf-8")):
            add(f, f"{prefix}/{f.relative_to(root).as_posix()}")

    if edition == "standard":
        add(HERE / "Dockerfile.standard", "Dockerfile")
        for n in [
            "apply_v018_sm75.py", "build_extensions.py", "release_v018.py", "test_v018_kernels.py",
            "sm75_config.py", "gdn_forward.cu", "gdn_chunk.cu", "sm75_gdn_tc.py",
            "qsa_sm75_paged.cu", "qsa_sm75_paged.py",
            "qsa_sm75_wmma.cu", "qsa_sm75_wmma.py", "qsa_sm75_prefill.py",
            "dcp_direct_a2a_fp32.cu", "dcp_direct_common.cuh", "qsa_direct_dcp_fp32.py",
            "topk_softmax_sm75.cu", "sm75_fused_fragments.py",
        ]:
            add(HERE / n, n)
    else:
        add(HERE / "Dockerfile.ultra", "Dockerfile")
        add_tree(ULTRA / "workbench", "ultra/workbench")
        add_tree(ULTRA / "runtime", "ultra/runtime")
        add_tree(ULTRA / "legacy-profiles", "ultra/legacy-profiles")
        add_tree(ULTRA / "tools", "ultra/tools")
        add(HERE / "release_v018.py", "release_v018.py")

    files = sorted((f for f in folder.rglob("*") if f.is_file()),
                   key=lambda f: f.relative_to(folder).as_posix().encode("utf-8"))
    bad_crlf = [
        f.relative_to(folder).as_posix()
        for f in files
        if f.suffix.lower() not in BINARY_SUFFIXES and b"\r\n" in f.read_bytes()
    ]
    if bad_crlf:
        raise ValueError(f"CRLF files detected: {bad_crlf[:5]}")
    digest = hashlib.sha256(b"".join(
        f.relative_to(folder).as_posix().encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest()
        for f in files
    )).hexdigest()
    print(edition, len(files), "inputs", digest, flush=True)
    return digest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("edition", choices=("standard", "ultra"))
    p.add_argument("--base")
    p.add_argument("--tag")
    p.add_argument("--build-arg", action="append")
    p.add_argument("--context", type=Path)
    args = p.parse_args()
    if args.context:
        stage(args.context, args.edition)
        return
    base = args.base or DEFAULT_BASE[args.edition]
    tag = args.tag or DEFAULT_TAG[args.edition]
    with tempfile.TemporaryDirectory(prefix="sm75-v018-") as td:
        ctx = Path(td) / "context"
        stage(ctx, args.edition)
        cmd = ["docker", "build", "-t", tag, "--build-arg", f"BASE_IMAGE={base}"]
        if args.edition == "standard":
            cmd.append("--network=none")
        for a in args.build_arg or []:
            cmd.extend(["--build-arg", a])
        cmd.append(str(ctx))
        subprocess.run(cmd, env=dict(os.environ, DOCKER_BUILDKIT="1"), check=True)
        subprocess.run(
            ["docker", "run", "--rm", "--network", "none", "--entrypoint", "python3",
             tag, "-B", "/opt/sm75-release/release_v018.py", args.edition, "--verify"],
            check=True,
        )


if __name__ == "__main__":
    main()
