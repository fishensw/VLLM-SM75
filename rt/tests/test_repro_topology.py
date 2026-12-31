#!/usr/bin/env python3
"""Reproducible build, topology, SpeedTest SSRF/auth, and CLI contract test suite (v0.2.2).

Usage:
  # Gate 0 offline static & unit checks (zero GPU / zero binary required):
  python rt/tests/test_repro_topology.py

  # Gate 1/2 live sm75-rt CLI checks (runs all offline checks first):
  python rt/tests/test_repro_topology.py --sm75-rt-bin /usr/local/bin/sm75-rt [--json-report report.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import types
from typing import Any, Callable

THIS_FILE = pathlib.Path(__file__).resolve()
RT_ROOT = THIS_FILE.parent.parent
REPO_ROOT = RT_ROOT.parent

EXPECTED_VERSION = "0.2.2"
EXPECTED_RUST_CHANNEL = "1.89.0"
EXPECTED_AOT_BASE = "nvidia/cuda:12.4.1-devel-ubuntu22.04"
EXPECTED_HUMMING_VERSION = "0.1.20"

EXPECTED_DEPLOY_FILES = [
    "README.md",
    "docker-compose.yml",
    "4xT10.env",
    "8xT10-G292-TP8.env",
    "8xT10-G292-DP2TP4.env",
    "2x2080Ti-22G.env",
    "4xT4.env",
]

RETIRED_MONOLITHS = [
    "qwen4_full.rs",
    "qwen4.rs",
    "qwen35.rs",
    "muse_glimmer.rs",
    "spec.rs",
    "spec_dflash2.rs",
    "spec_gpu.rs",
    "spec_mtp.rs",
]

REQUIRED_MODULAR_FILES = [
    "lib.rs",
    "context.rs",
    "real_verify.rs",
    "common/mod.rs",
    "spec/mod.rs",
    "models/mod.rs",
    "models/qwen4/mod.rs",
    "models/qwen38/mod.rs",
    "models/muse/mod.rs",
]

EXPECTED_PREFLIGHT_CHECKS = [
    "driver_cuda_sm75",
    "pcie_p2p_uva",
    "numa_root_complex",
    "dev_shm",
    "cgroup_ram",
    "rlimits",
    "nccl_env",
    "storage_cache_model",
    "nvapi_t10_pstate",
]

# Dynamic patterns so this script contains zero literal private IPs/paths.
PRIVATE_IP_RE = re.compile(r"\b" + r"\.".join(["10", "76"]) + r"\.\d{1,3}\.\d{1,3}\b")
PRIVATE_IP_PREFIX_RE = re.compile(r"\b" + r"\.".join(["10", "76"]) + r"\.")
PRIVATE_HOST_PATH_RE = re.compile(
    r"(?:"
    + "/".join(["", "mnt", "cache"])
    + r"\b|"
    + "/".join(["", "appdata", "alist"])
    + r"\b|"
    + "/".join(["", "data", "alist"])
    + r"\b|"
    + "/".join(["", "root", "models"])
    + r"\b)",
    re.IGNORECASE,
)


def read_text_lf(path: pathlib.Path) -> str:
    raw = path.read_bytes()
    if b"\r" in raw:
        raise AssertionError(f"{path.relative_to(REPO_ROOT)} contains CR bytes (must be pure LF)")
    return raw.decode("utf-8")


def non_comment_lines(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        out.append(stripped)
    return out


def extract_json_object(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise AssertionError("expected JSON on stdout, got empty output")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise AssertionError(f"could not locate JSON object in stdout: {text[:300]!r}")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise AssertionError(f"expected JSON object, got {type(parsed).__name__}")
    return parsed


# ---------------------------------------------------------------------------
# Offline Gate 0 Checks (Always Run)
# ---------------------------------------------------------------------------


def check_cargo_and_toolchain() -> None:
    cargo_toml = read_text_lf(RT_ROOT / "Cargo.toml")
    m = re.search(r'^version\s*=\s*"([^"]+)"', cargo_toml, re.MULTILINE)
    assert m is not None, "rt/Cargo.toml missing workspace package version"
    assert m.group(1) == EXPECTED_VERSION, (
        f"rt/Cargo.toml version must be {EXPECTED_VERSION!r}, got {m.group(1)!r}"
    )

    toolchain = read_text_lf(RT_ROOT / "rust-toolchain.toml")
    mc = re.search(r'^channel\s*=\s*"([^"]+)"', toolchain, re.MULTILINE)
    assert mc is not None, "rt/rust-toolchain.toml missing channel"
    assert mc.group(1) == EXPECTED_RUST_CHANNEL, (
        f"rt/rust-toolchain.toml channel must be {EXPECTED_RUST_CHANNEL!r}, got {mc.group(1)!r}"
    )


def check_dockerfile_rt_standard() -> None:
    df_path = RT_ROOT / "docker" / "Dockerfile.rt-standard"
    text = read_text_lf(df_path)
    active = non_comment_lines(text)
    active_joined = "\n".join(active)

    assert f"ARG AOT_BASE_IMAGE={EXPECTED_AOT_BASE}" in active, (
        f"Dockerfile.rt-standard must default AOT_BASE_IMAGE={EXPECTED_AOT_BASE}"
    )
    assert f"ARG HUMMING_VERSION={EXPECTED_HUMMING_VERSION}" in active, (
        f"Dockerfile.rt-standard must pin HUMMING_VERSION={EXPECTED_HUMMING_VERSION}"
    )
    assert (
        'humming-kernels==${HUMMING_VERSION}' in active_joined
        or f"humming-kernels=={EXPECTED_HUMMING_VERSION}" in active_joined
    ), "Dockerfile.rt-standard must install pinned humming-kernels==0.1.20"
    assert "/opt/sm75/build-manifest.json" in active_joined, (
        "Dockerfile.rt-standard must emit & install /opt/sm75/build-manifest.json"
    )

    # Zero hardcoded topology-sensitive NCCL env overrides on active instructions.
    for forbidden in ("NCCL_P2P_LEVEL=SYS", "NCCL_IGNORE_CPU_AFFINITY=1"):
        assert forbidden not in active_joined, (
            f"Dockerfile.rt-standard must NOT statically hardcode {forbidden}"
        )

    # Zero mandatory private vllm-sm75:v0.1.8 default on active ARG/FROM lines.
    private_tag = "vllm-sm75:" + "v0.1.8"
    for line in active:
        if line.startswith(("ARG ", "FROM ")):
            assert private_tag not in line, (
                f"Dockerfile.rt-standard must not default to private image in: {line}"
            )


def check_dockerfile_rt_ultra() -> None:
    df_path = RT_ROOT / "docker" / "Dockerfile.rt-ultra"
    text = read_text_lf(df_path)
    active = non_comment_lines(text)

    # Must explicitly verify dead legacy Node workbench & duplicate legacy-profiles are absent.
    active_joined = "\n".join(active)
    assert "! test -e /opt/sm75-workbench/console/server.mjs" in active_joined, (
        "Dockerfile.rt-ultra must guard against legacy server.mjs"
    )
    assert "! test -d /opt/sm75-workbench/legacy-profiles" in active_joined, (
        "Dockerfile.rt-ultra must guard against duplicate legacy-profiles"
    )

    # Must NEVER COPY server.mjs or legacy-profiles/ into the final image.
    for line in active:
        if "server.mjs" in line:
            assert "! test -e" in line, f"Unexpected active server.mjs reference: {line}"
        if "legacy-profiles" in line:
            assert "! test -d" in line, f"Unexpected active legacy-profiles reference: {line}"


def check_pstate_entrypoint_guard() -> None:
    ep_path = RT_ROOT / "docker" / "rt-pstate-entrypoint.sh"
    text = read_text_lf(ep_path)

    assert "detect_t10_gpu_ids" in text, "rt-pstate-entrypoint.sh missing T10 GPU detection guard"
    assert "tesla t10" in text.lower(), "rt-pstate-entrypoint.sh must match Tesla T10 explicitly"
    assert "find_nvapi_lib" in text and "libnvidia-api.so.1" in text, (
        "rt-pstate-entrypoint.sh must guard on libnvidia-api.so.1 presence"
    )
    assert 'if [[ -n "${T10_GPU_IDS}" && -n "${NVAPI_SO}" ]]; then' in text, (
        "rt-pstate-entrypoint.sh must launch nvidia-pstated ONLY when BOTH T10 and NVAPI are present"
    )
    assert 'elif [[ -z "${T10_GPU_IDS}" ]]; then' in text, (
        "rt-pstate-entrypoint.sh must cleanly skip pstated on non-T10 GPUs (2080Ti/T4)"
    )


def check_deploy_profiles_clean() -> None:
    deploy_dir = RT_ROOT / "deploy"
    assert deploy_dir.is_dir(), f"Missing deploy directory: {deploy_dir}"

    for fname in EXPECTED_DEPLOY_FILES:
        fpath = deploy_dir / fname
        assert fpath.is_file(), f"Missing required deploy artifact: rt/deploy/{fname}"
        text = read_text_lf(fpath)
        assert not PRIVATE_IP_RE.search(text) and not PRIVATE_IP_PREFIX_RE.search(text), (
            f"rt/deploy/{fname} leaks private LAN IP"
        )
        assert not PRIVATE_HOST_PATH_RE.search(text), (
            f"rt/deploy/{fname} leaks private host path"
        )

    # Verify docker-compose.yml references shm_size and preflight/ultra/standard services.
    compose = read_text_lf(deploy_dir / "docker-compose.yml")
    assert "shm_size" in compose, "rt/deploy/docker-compose.yml must configure shm_size"


def check_original_test_server_auth_and_ssrf() -> None:
    script_path = RT_ROOT / "ultra" / "workbench" / "console" / "original-test-server.py"
    source = read_text_lf(script_path)

    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("sm75_original_test_server_mod", str(script_path))
        assert spec is not None and spec.loader is not None, f"Failed to load {script_path}"
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = prev_dont_write

    class FakeUrl:
        def __init__(self, scheme: str, host: str, port: int | None):
            self.scheme = scheme
            self.host = host
            self.port = port

        def copy_with(self, **kwargs: Any) -> "FakeUrl":
            return FakeUrl(
                kwargs.get("scheme", self.scheme),
                kwargs.get("host", self.host),
                kwargs.get("port", self.port),
            )

    class FakeHeaders(dict):
        def get(self, key: str, default: Any = None) -> Any:
            return super().get(key.lower(), default)

        def __setitem__(self, key: str, val: Any) -> None:
            super().__setitem__(key.lower(), val)

        def __contains__(self, key: object) -> bool:
            if isinstance(key, str):
                return super().__contains__(key.lower())
            return False

        def pop(self, key: str, *args: Any) -> Any:
            return super().pop(key.lower(), *args)

    def make_req(scheme: str, host: str, port: int | None, headers: dict[str, str]) -> Any:
        fh = FakeHeaders()
        for k, v in headers.items():
            fh[k] = v
        return types.SimpleNamespace(url=FakeUrl(scheme, host, port), headers=fh)

    prev_hosts = os.environ.get("SM75_LOCAL_ENGINE_HOSTS")
    prev_key = os.environ.get("SM75_ENGINE_KEY")
    prev_key_file = os.environ.get("SM75_ENGINE_KEY_FILE")
    try:
        # RFC 5737 documentation/test IPs only (zero private LAN IPs).
        os.environ["SM75_LOCAL_ENGINE_HOSTS"] = "192.0.2.10, 198.51.100.20, [::1]"
        os.environ["SM75_ENGINE_KEY"] = "real-engine-secret-key"
        os.environ.pop("SM75_ENGINE_KEY_FILE", None)

        allowed = mod._allowed_engine_hosts()
        for expected_host in ("127.0.0.1", "localhost", "::1", "192.0.2.10", "198.51.100.20"):
            assert expected_host in allowed, f"expected {expected_host} in allowed hosts"

        # Case-insensitive placeholder / empty auth on local + SM75_LOCAL_ENGINE_HOSTS -> inject!
        positive_cases = [
            make_req("http", "127.0.0.1", 8000, {"Authorization": "Bearer sm75-managed"}),
            make_req("http", "192.0.2.10", 8000, {"Authorization": "BEARER SM75-MANAGED"}),
            make_req("http", "198.51.100.20", 8000, {"x-api-key": "SM75-Managed"}),
            make_req("http", "localhost", 8000, {"Authorization": "sm75-managed"}),
            make_req("http", "192.0.2.10", 8000, {}),
        ]
        for idx, req in enumerate(positive_cases):
            assert mod._should_inject_engine_key(req, 8000, allowed) is True, (
                f"positive case #{idx} ({req.url.host}:{req.url.port}) must rewrite & inject key"
            )

        # Simulate the exact rewrite branch in original-test-server.py and verify source parity.
        assert "request.url = request.url.copy_with(scheme='http', host='127.0.0.1', port=engine_port)" in source
        assert "request.headers['authorization'] = 'Bearer ' + key" in source
        assert "request.headers['x-api-key'] = key" in source

        req_rw = make_req(
            "https",
            "192.0.2.10",
            8000,
            {"Authorization": "BeArEr Sm75-MaNaGeD", "x-api-key": "SM75-MANAGED"},
        )
        assert mod._should_inject_engine_key(req_rw, 8000, allowed) is True
        req_rw.url = req_rw.url.copy_with(scheme="http", host="127.0.0.1", port=8000)
        key = mod._engine_key()
        assert key == "real-engine-secret-key"
        req_rw.headers["authorization"] = "Bearer " + key
        req_rw.headers["x-api-key"] = key
        assert req_rw.url.scheme == "http" and req_rw.url.host == "127.0.0.1" and req_rw.url.port == 8000
        assert req_rw.headers["authorization"] == "Bearer real-engine-secret-key"
        assert req_rw.headers["x-api-key"] == "real-engine-secret-key"

        # Strict SSRF isolation: external hosts, wrong ports, and explicit user API keys NEVER rewrite!
        negative_cases = [
            make_req("https", "api.openai.com", 443, {"Authorization": "Bearer sm75-managed"}),
            make_req("http", "api.openai.com", 8000, {"Authorization": "Bearer sm75-managed"}),
            make_req("http", "203.0.113.99", 8000, {"Authorization": "Bearer sm75-managed"}),
            make_req("http", "169.254.169.254", 8000, {}),
            make_req("http", "127.0.0.1", 9999, {"Authorization": "Bearer sm75-managed"}),
            make_req("http", "192.0.2.10", 1616, {"Authorization": "Bearer sm75-managed"}),
            make_req("http", "127.0.0.1", 8000, {"Authorization": "Bearer sk-user-external-key"}),
            make_req("ftp", "127.0.0.1", 8000, {}),
        ]
        for idx, req in enumerate(negative_cases):
            assert mod._should_inject_engine_key(req, 8000, allowed) is False, (
                f"SSRF / negative case #{idx} ({req.url.scheme}://{req.url.host}:{req.url.port}) MUST be blocked"
            )
    finally:
        if prev_hosts is None:
            os.environ.pop("SM75_LOCAL_ENGINE_HOSTS", None)
        else:
            os.environ["SM75_LOCAL_ENGINE_HOSTS"] = prev_hosts
        if prev_key is None:
            os.environ.pop("SM75_ENGINE_KEY", None)
        else:
            os.environ["SM75_ENGINE_KEY"] = prev_key
        if prev_key_file is not None:
            os.environ["SM75_ENGINE_KEY_FILE"] = prev_key_file


def check_sm75_models_monoliths_retired() -> None:
    models_src = RT_ROOT / "crates" / "sm75-models" / "src"
    for legacy_file in RETIRED_MONOLITHS:
        p = models_src / legacy_file
        assert not p.exists(), f"Retired legacy monolith must be deleted: {p.relative_to(REPO_ROOT)}"
    for req_rel in REQUIRED_MODULAR_FILES:
        p = models_src / req_rel
        assert p.is_file(), f"Missing modular sm75-models file: {p.relative_to(REPO_ROOT)}"


# ---------------------------------------------------------------------------
# Optional Live `sm75-rt` CLI Checks (Gate 1/2)
# ---------------------------------------------------------------------------


def run_rt_cmd(
    bin_path: str, args: list[str], extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [bin_path, *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )


def check_live_doctor_preflight(bin_path: str) -> None:
    # Parse stdout JSON even if exit != 0 (expected on CPU-only build hosts without GPUs).
    proc = run_rt_cmd(bin_path, ["doctor", "--preflight", "--skip-p2p", "--json"])
    report = extract_json_object(proc.stdout)

    checks = report.get("preflight_checks")
    assert isinstance(checks, list), "doctor --preflight --json missing preflight_checks list"
    names = [c.get("name") for c in checks if isinstance(c, dict)]
    for expected in EXPECTED_PREFLIGHT_CHECKS:
        assert expected in names, f"doctor preflight_checks missing {expected!r} (got {names})"

    for key in ("host_topology", "recommended_nccl_env", "topology_recommendation"):
        assert key in report and report[key] is not None, (
            f"doctor --preflight --json missing {key!r}"
        )


def check_live_zero_shadow_cli(bin_path: str) -> None:
    # 1. --preset long --max-num-seqs 4 -> resolved.max_num_seqs == 4
    p1 = run_rt_cmd(
        bin_path,
        [
            "--print-effective-config",
            "--gpus",
            "4",
            "--vram-gib",
            "16",
            "--arch",
            "qwen4",
            "--quant",
            "nvfp4",
            "--preset",
            "long",
            "--max-num-seqs",
            "4",
        ],
    )
    assert p1.returncode == 0, f"--preset long --max-num-seqs 4 failed: {p1.stderr}"
    r1 = extract_json_object(p1.stdout)
    res1 = r1.get("resolved", {})
    assert res1.get("max_num_seqs") == 4, (
        f"expected resolved.max_num_seqs == 4, got {res1.get('max_num_seqs')!r}"
    )

    # 2. SM75_IDLE_COALESCE_MS=0 -> idle_coalesce_ms == 0 AND packed_prefill_wait_ms == 0
    p2 = run_rt_cmd(
        bin_path,
        [
            "--print-effective-config",
            "--gpus",
            "4",
            "--vram-gib",
            "16",
            "--arch",
            "qwen4",
            "--quant",
            "nvfp4",
        ],
        extra_env={"SM75_IDLE_COALESCE_MS": "0"},
    )
    assert p2.returncode == 0, f"SM75_IDLE_COALESCE_MS=0 failed: {p2.stderr}"
    r2 = extract_json_object(p2.stdout)
    res2 = r2.get("resolved", {})
    assert res2.get("idle_coalesce_ms") == 0, (
        f"expected resolved.idle_coalesce_ms == 0, got {res2.get('idle_coalesce_ms')!r}"
    )
    assert res2.get("packed_prefill_wait_ms") == 0, (
        f"expected resolved.packed_prefill_wait_ms == 0, got {res2.get('packed_prefill_wait_ms')!r}"
    )

    # 3. --muse-radix-slots 4 -> resolved.muse_radix_slots == 4
    p3 = run_rt_cmd(
        bin_path,
        [
            "--print-effective-config",
            "--gpus",
            "4",
            "--vram-gib",
            "16",
            "--arch",
            "muse_glimmer",
            "--quant",
            "nvfp4",
            "--muse-radix-slots",
            "4",
        ],
    )
    assert p3.returncode == 0, f"--muse-radix-slots 4 failed: {p3.stderr}"
    r3 = extract_json_object(p3.stdout)
    res3 = r3.get("resolved", {})
    assert res3.get("muse_radix_slots") == 4, (
        f"expected resolved.muse_radix_slots == 4, got {res3.get('muse_radix_slots')!r}"
    )


def check_live_plan_manifest(bin_path: str) -> None:
    proc = run_rt_cmd(
        bin_path,
        [
            "--gpus",
            "4",
            "--vram-gib",
            "16",
            "--arch",
            "qwen4",
            "--quant",
            "nvfp4",
            "plan",
            "--manifest",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"sm75-rt plan --manifest --json failed: {proc.stderr}"
    report = extract_json_object(proc.stdout)
    manifest = report.get("reproducibility_manifest")
    assert isinstance(manifest, dict), "plan --manifest --json missing reproducibility_manifest object"

    for key in ("release_version", "config_fingerprint", "host_topology", "recommended_nccl_env"):
        assert key in manifest and manifest[key] is not None, (
            f"reproducibility_manifest missing required field {key!r}"
        )


def run_suite(sm75_rt_bin: str | None) -> tuple[bool, list[dict[str, Any]]]:
    checks: list[tuple[str, Callable[[], None]]] = [
        ("offline.cargo_and_rust_toolchain", check_cargo_and_toolchain),
        ("offline.dockerfile_rt_standard", check_dockerfile_rt_standard),
        ("offline.dockerfile_rt_ultra", check_dockerfile_rt_ultra),
        ("offline.pstate_entrypoint_t10_nvapi_guard", check_pstate_entrypoint_guard),
        ("offline.deploy_profiles_zero_private_leaks", check_deploy_profiles_clean),
        ("offline.original_test_server_auth_and_ssrf", check_original_test_server_auth_and_ssrf),
        ("offline.sm75_models_monoliths_retired", check_sm75_models_monoliths_retired),
    ]
    if sm75_rt_bin:
        checks.extend(
            [
                ("live.doctor_preflight_9_checks", lambda: check_live_doctor_preflight(sm75_rt_bin)),
                ("live.zero_shadow_effective_config", lambda: check_live_zero_shadow_cli(sm75_rt_bin)),
                ("live.plan_reproducibility_manifest", lambda: check_live_plan_manifest(sm75_rt_bin)),
            ]
        )

    results: list[dict[str, Any]] = []
    all_ok = True
    for name, fn in checks:
        try:
            fn()
            results.append({"name": name, "ok": True})
            print(f"[PASS] {name}")
        except Exception as exc:  # noqa: BLE001
            all_ok = False
            results.append({"name": name, "ok": False, "error": str(exc)})
            print(f"[FAIL] {name}: {exc}", file=sys.stderr)
    return all_ok, results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="VLLM-SM75-RT v0.2.2 Reproducibility, Topology & CLI Contract Suite"
    )
    parser.add_argument(
        "--sm75-rt-bin",
        default=os.environ.get("SM75_RT_BIN_TEST", "").strip() or None,
        help="Optional path to sm75-rt binary for live doctor/plan/effective-config CLI checks",
    )
    parser.add_argument(
        "--json-report",
        default=None,
        help="Optional path to write structured JSON verification summary",
    )
    args = parser.parse_args()

    ok, results = run_suite(args.sm75_rt_bin)
    summary = {
        "suite": "test_repro_topology",
        "version": EXPECTED_VERSION,
        "sm75_rt_bin": args.sm75_rt_bin,
        "passed": ok,
        "passed_count": sum(1 for r in results if r["ok"]),
        "total_count": len(results),
        "checks": results,
    }
    if args.json_report:
        out_path = pathlib.Path(args.json_report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nSummary: {summary['passed_count']}/{summary['total_count']} checks passed "
        f"({'OK' if ok else 'FAILED'})"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
