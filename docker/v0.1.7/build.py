#!/usr/bin/env python3
"""Create a minimal Docker context and build v0.1.7 Standard or Ultra from scratch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / "vllm-main-sm75"
KV = HERE.parent / "vllm-sm75-beta7"
ULTRA = HERE / "ultra"
BASE = {"standard": "vllm/vllm-openai:v0.35.0", "ultra": "vllm-sm75:v0.1.7"}
BASE_ID = {
    "standard": "sha256:0096fc94b83c5ebd83f41dfd64b2a15760996a07b5bea8a40bcb0f279bca5bbf",
    "ultra": "sha256:e29a609693b421b6819da529ba83d36993116917819033052e1456328dccdcd0",
}
TAG = {"standard": "vllm-sm75:v0.1.7", "ultra": "vllm-sm75:v0.1.7-ultra"}
BINARY_SUFFIXES = {".png", ".ico"}


def stage(folder, edition):
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("Select an empty context directory")

    def add(src, dest):
        if not src.is_file() or src.is_symlink():
            raise ValueError(f"Missing input or unexpected link: {src}")
        target = folder / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)

    def add_tree(root, prefix):
        if not root.is_dir():
            raise ValueError(f"Missing source directory: {root}")
        for f in sorted((p for p in root.rglob("*") if p.is_file()),
                        key=lambda p: p.relative_to(root).as_posix().encode("utf-8")):
            if f.is_symlink():
                raise ValueError(f"Unexpected symlink: {f}")
            add(f, f"{prefix}/{f.relative_to(root).as_posix()}")

    recipe = (HERE / ("Dockerfile." + edition)).read_text(encoding="utf8")
    if edition == "ultra":
        add_tree(ULTRA / "workbench", "ultra/workbench")
        add_tree(ULTRA / "runtime", "ultra/runtime")
        for f in sorted((KV / "profiles").glob("*.json"),
                        key=lambda p: p.name.encode("utf-8")):
            add(f, "legacy-profiles/" + f.name)
        add(KV / "cards/patch_sidebar.py", "patch_sidebar.py")
        for n in ["release.py", "engine.sha256"]:
            add(HERE / n, n)
        for n in ["client.js", "engine.js", "install_metrics.py", "test-metrics.mjs", "toolbar.css"]:
            add(HERE / "metrics" / n, "metrics/" + n)
        for n in ["card-rules.mjs", "card-ui.js", "card-ui.css", "generate.mjs", "test-rules.mjs", "test_ui.mjs"]:
            add(KV / "cards" / n, "cards/" + n)
    else:
        recipe = (MAIN / "Dockerfile").read_text(encoding="utf8") + "\n" + recipe
        for n in [
            "flashqla-sm75/gdn_forward.cu", "flashqla-sm75/sm_legacy.py", "apply_main_sm75.py",
            "patches/0001-sm75-flashqla.patch", "patches/0002-sm75-flashinfer.patch",
            "patches/0005-sm75-dflash2-bf16-transport.patch", "patches/0006-qwen4-native-chat.patch",
            "patches/qsa_dcp.py", "patches/qsa_sm75_flashinfer_prefill.py",
            "patches/gds_eviction.py", "patches/qwen4_renderer.py",
        ]:
            add(MAIN / n, n)
        for n in [
            "baseline.sha256", "prefill.sha256", "0007-nvfp4.patch", "0008-prefill.patch",
            "0009-fp8-concurrency.patch", "0010-four-way.patch", "0011-ipc-warmup.patch",
            "qsa_nvfp4_sm75.py", "qsa_prefill_sm75.py", "sm75_kv_report.py",
        ]:
            add(KV / n, "overlay/" + n)
        for n in ["install.py", "patch_flashinfer.py"]:
            add(KV / "cards" / n, "overlay/" + n)
        for n in ["release.py", "engine.sha256"]:
            add(HERE / n, "overlay/" + n)
        add(KV / "serve_four.py", "serve_four.py")
        n = "profiles/qwen4-35b-a3b-nvfp4-tp4-dflash2-nvfp4kv-agent.json"
        add(KV / n, n)

    (folder / "Dockerfile").write_bytes(recipe.encode())
    # WindowsPath folds case during comparison. Use one portable order for the manifest.
    files = sorted((f for f in folder.rglob("*") if f.is_file()),
                   key=lambda f: f.relative_to(folder).as_posix().encode("utf-8"))
    bad_crlf = [
        f.relative_to(folder).as_posix()
        for f in files
        if f.suffix.lower() not in BINARY_SUFFIXES and b"\r\n" in f.read_bytes()
    ]
    if bad_crlf:
        raise ValueError(f"Check out the release sources with LF endings: {bad_crlf[:5]}")
    print(
        edition, len(files), "inputs",
        hashlib.sha256(b"".join(
            f.relative_to(folder).as_posix().encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest()
            for f in files
        )).hexdigest(),
        flush=True,
    )


def inspect(ref):
    return json.loads(subprocess.check_output(["docker", "image", "inspect", ref]))[0]


def build(opts):
    edition = opts.edition
    base = opts.base or BASE[edition]
    expected = opts.base_id or BASE_ID[edition]
    if inspect(base)["Id"] != expected:
        raise ValueError("Unexpected parent image. Specify a verified --base and --base-id.")
    target = opts.tag or TAG[edition]
    if not opts.iidfile and subprocess.check_output(["docker", "image", "ls", "-q", target]).strip():
        raise ValueError(f"Tag {target} already exists. Use --iidfile for a candidate.")
    with tempfile.TemporaryDirectory(prefix="sm75-release-") as scratch:
        ctx = Path(scratch) / "context"
        stage(ctx, edition)
        iidpath = opts.iidfile or (Path(scratch) / "built.iid")
        if iidpath.exists() or iidpath.is_symlink():
            raise ValueError("Select a fresh iid file")
        cmd = ["docker", "build", "--iidfile", str(iidpath), "--build-arg", "BASE_IMAGE=" + base]
        if edition == "standard":
            cmd.append("--network=none")
        for arg in opts.build_arg or []:
            cmd.extend(["--build-arg", arg])
        cmd.append(str(ctx))
        subprocess.run(cmd, env=dict(os.environ, DOCKER_BUILDKIT="1"), check=True)
        iid = iidpath.read_text().strip()
        info = inspect(iid)
        if info["Id"] != iid or info["Config"]["Labels"]["org.opencontainers.image.version"] != TAG[edition].split(":")[1]:
            raise ValueError("Invalid image metadata")
        subprocess.run(
            ["docker", "run", "--rm", "--network", "none", "--entrypoint", "python3",
             iid, "-B", "/opt/sm75-release/release.py", edition, "--verify"],
            check=True,
        )
        if not opts.iidfile:
            subprocess.run(["docker", "image", "tag", iid, target], check=True)
        print(iid)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("edition", choices=BASE)
    p.add_argument("--base")
    p.add_argument("--base-id")
    p.add_argument("--build-arg", action="append", help="Extra Docker --build-arg KEY=VAL (e.g. NPM_REGISTRY=...)")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--tag")
    action.add_argument("--iidfile", type=Path)
    action.add_argument("--context", type=Path, help="Only stage the allow-listed Docker context")
    args = p.parse_args()
    if args.context:
        stage(args.context, args.edition)
    else:
        build(args)
