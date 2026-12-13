"""Install the opt-in common runtime after the reviewed speculative overlay.

This performs a hash-checked, explicitly recorded transformation of the V2
runner. No imports of Torch, compilation, network, model, or user data access.
Fast images may stage modules before fast_compile installs the final runner.
"""
import argparse
import ast
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import stat
import tempfile


ROOT = Path(__file__).resolve().parent
RUNNER_REL = Path("v1/worker/gpu/model_runner.py")
HOOK = (
    "\n# Local SM75 common dense GDN metadata preparation; opt-in.\n"
    "import sm75_gdn_runtime as _sm75_gdn_common\n"
    "_sm75_gdn_common.install()\n"
).encode("utf-8")


def digest(data):
    return sha256(data).hexdigest()


def expected_runner_bytes(original, manifest):
    if digest(original) != manifest["base_runner_sha256"]:
        raise ValueError("Unreviewed V2 runner; install speculative overlay first")
    if b"_sm75_gdn_meta.install()" not in original:
        raise ValueError("Existing speculative GDN hook is missing")
    result = original + HOOK
    if digest(result) != manifest["installed_runner_sha256"]:
        raise ValueError("Runtime runner transformation does not match manifest")
    return result


def validated_payload(source):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != 1:
        raise ValueError("Unsupported runtime-common manifest schema")
    names = {"sm75_gdn_runtime.py", "sm75_gdn_kernels.py"}
    if set(manifest["modules"]) != names:
        raise ValueError("Runtime-common manifest must list exactly two modules")
    payload = {}
    for name, expected in manifest["modules"].items():
        data = (source / name).read_bytes()
        if digest(data) != expected:
            raise ValueError("Runtime-common source hash mismatch: " + name)
        ast.parse(data, filename=name)
        payload[name] = data
    return manifest, payload


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644
    fd, temp_name = tempfile.mkstemp(prefix=".sm75-common-", dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        temp.chmod(mode)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def install(source, package, evidence, stage_only=False):
    source, package, evidence = Path(source), Path(package), Path(evidence)
    manifest, payload = validated_payload(source)
    runner_path = package / RUNNER_REL
    runner = None
    before = None
    if not stage_only:
        original = runner_path.read_bytes()
        before = digest(original)
        if before == manifest["installed_runner_sha256"]:
            runner = original
            if original.count(HOOK) != 1:
                raise ValueError("Invalid installed runtime-common hook")
        else:
            runner = expected_runner_bytes(original, manifest)
        ast.parse(runner, filename=str(runner_path))
    # All source and target contracts are checked before changing any file.
    for name, data in payload.items():
        atomic_write(package.parent / name, data)
    if runner is not None:
        atomic_write(runner_path, runner)
    record = {
        "schema": 1,
        "mode": "staged" if stage_only else "installed",
        "modules": {name: digest(data) for name, data in payload.items()},
        "runner": {
            "path": RUNNER_REL.as_posix(), "before_sha256": before,
            "base_sha256": manifest["base_runner_sha256"],
            "installed_sha256": digest(runner) if runner is not None else None,
        },
        "default_flags": {
            "SM75_GDN_DECODE_STAGE": "0", "SM75_GDN_SKIP_UNUSED_CHUNKS": "0",
        },
    }
    atomic_write(evidence, (json.dumps(record, indent=2) + "\n").encode())
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--package-dir", type=Path)
    parser.add_argument("--evidence", type=Path,
                        default=Path("/opt/vllm-sm75/evidence/runtime-common-files.json"))
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    package = args.package_dir
    if package is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or spec.origin is None:
            raise RuntimeError("vLLM package not found")
        package = Path(spec.origin).resolve().parent
    print(json.dumps(install(args.source, package, args.evidence, args.stage_only), indent=2))


if __name__ == "__main__":
    main()
