#!/usr/bin/env python3
"""Offline release verification gate for vLLM-SM75 v0.1.8 Standard and Ultra."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import inspect
import json
import os
from pathlib import Path
import re
import subprocess


def verify_standard() -> None:
    assert md.version("vllm").split("+")[0] == "0.35.0"
    assert md.version("flashinfer-python") == "0.7.6.post1"
    assert md.version("flashinfer-cubin") == "0.7.6.post1"
    assert md.version("humming-kernels") == "0.1.20"

    site = Path(md.distribution("vllm").locate_file(""))
    qwen4 = site / "vllm/models/qwen4_exp/nvidia"
    fla_ops = site / "vllm/third_party/flash_linear_attention/ops"

    # 1. Verify all 6 SM75 CUDA .so extensions exist and target only sm_75
    so_targets = [
        site / "flash_qla_legacy_gdn.so",
        fla_ops / "libgdn_chunk.so",
        qwen4 / "qwen4_sm75_qsa_wmma.so",
        qwen4 / "ops/qwen4_sm75_qsa_paged.so",
        qwen4 / "qwen4_sm75_dcp_direct_fp32.so",
        site / "vllm/model_executor/layers/fused_moe/router/sm75_topk_softmax.so",
    ]
    for so in so_targets:
        assert so.is_file(), f"Missing extension: {so}"
        out = subprocess.check_output(["cuobjdump", "--list-elf", str(so)], text=True)
        archs = sorted(set(re.findall(r"sm_[0-9]+", out)))
        assert archs == ["sm_75"], f"{so.name} unexpected archs: {archs}"

    # 2. Verify PR #16 GDN checkpoint ABI is preserved on flash_qla_legacy_gdn
    import torch
    import flash_qla_legacy_gdn
    from vllm_sm75_flashqla import _validate_extension
    _validate_extension(flash_qla_legacy_gdn)
    assert hasattr(flash_qla_legacy_gdn, "gdn_forward_varlen")

    # 3. Verify Torch op libraries, Python modules & gdn_tc v0.35 checkpoint signatures
    torch.ops.load_library(str(qwen4 / "qwen4_sm75_qsa_wmma.so"))
    assert hasattr(torch.ops, "qwen4_sm75") and hasattr(torch.ops.qwen4_sm75, "qsa_wmma")
    torch.ops.load_library(str(qwen4 / "qwen4_sm75_dcp_direct_fp32.so"))
    assert hasattr(torch.ops.qwen4_sm75, "direct_dcp_a2a_lse_reduce")
    importlib.import_module("vllm.models.qwen4_exp.nvidia.ops.qsa_sm75_paged")
    importlib.import_module("vllm.models.qwen4_exp.nvidia.qsa_sm75_wmma")
    importlib.import_module("vllm.models.qwen4_exp.nvidia.qsa_sm75_prefill")
    importlib.import_module("vllm.models.qwen4_exp.nvidia.qsa_direct_dcp_fp32")
    importlib.import_module("vllm.model_executor.layers.sm75_fused_fragments")
    ts_mod = importlib.import_module("vllm.model_executor.layers.fused_moe.router.sm75_topk_softmax")
    assert hasattr(ts_mod, "fused_topk_softmax_token_alpha")

    gdn_tc = importlib.import_module("vllm.third_party.flash_linear_attention.ops.sm75_gdn_tc")
    gdn_tc.lib()
    for fn_name in ("chunk_gated_delta_rule_fwd", "chunk_gated_delta_rule_fwd_h"):
        sig = inspect.signature(getattr(gdn_tc, fn_name))
        assert "checkpoint_state" in sig.parameters and "checkpoint_offsets" in sig.parameters, (
            f"sm75_gdn_tc.{fn_name} missing v0.35 checkpoint params: {sig}"
        )

    # 4. Verify unified SM75Config single source of truth & backward compatibility
    from vllm import envs as vllm_envs
    from vllm.sm75_config import get_sm75_config
    for k in (
        "VLLM_SM75_PROFILE",
        "VLLM_SM75_OVERRIDES",
        "VLLM_SM75_PREFER_HUMMING",
        "VLLM_SM75_HUMMING_FP8_DENSE",
        "VLLM_SM75_QSA_FLASHINFER_PREFILL",
        "VLLM_QWEN4_SM75_TUNING",
        "VLLM_SM75_QSA_INDEXER_CUBLAS",
        "VLLM_SM75_QSA_INDEXER_FP16_SCORES",
        "VLLM_SM75_QSA_ATTN_CUDA",
        "VLLM_QWEN4_SM75_FUSED_FRAGMENTS",
        "VLLM_QWEN4_SM75_GDN_WARPS",
        "VLLM_SM75_DIRECT_DCP",
        "VLLM_SM75_SYMM_HC",
        "VLLM_SM75_DRAFT_LOCAL_ARGMAX",
        "VLLM_SM75_BATCH_SHARDED_SAMPLING",
        "VLLM_SM75_GDN_TC",
        "VLLM_SM75_GDN_TC_WU",
        "VLLM_MOE_TOPK_NORM_CALIBRATION",
        "VLLM_MOE_K_TRAIN",
        "VLLM_MOE_ALPHA_MAX",
    ):
        assert k in vllm_envs.environment_variables, f"Unregistered vLLM env: {k}"

    saved_env = {k: os.environ.get(k) for k in ("VLLM_SM75_PROFILE", "VLLM_SM75_OVERRIDES", "VLLM_SM75_GDN_TC")}
    try:
        for k in saved_env:
            os.environ.pop(k, None)
        cfg_auto = get_sm75_config()
        assert (
            cfg_auto.resolved_profile == "full"
            and cfg_auto.gdn_tc
            and cfg_auto.prefer_humming
            and cfg_auto.gdn_warps == 2
            and not cfg_auto.symm_hc
            and cfg_auto.draft_local_argmax
            and cfg_auto.batch_sharded_sampling
        )
        from vllm.model_executor.layers.quantization.utils.humming.priority import prefers_humming
        assert prefers_humming(75) is True

        os.environ["VLLM_SM75_PROFILE"] = "off"
        cfg_off = get_sm75_config()
        assert cfg_off.resolved_profile == "off" and not cfg_off.gdn_tc and not cfg_off.prefer_humming

        os.environ["VLLM_SM75_PROFILE"] = "auto"
        os.environ["VLLM_SM75_OVERRIDES"] = '{"gdn_tc": false, "gdn_warps": 4}'
        cfg_ov = get_sm75_config()
        assert not cfg_ov.gdn_tc and cfg_ov.gdn_warps == 4 and cfg_ov.prefer_humming
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    from humming.config.config import LayerConfig
    assert hasattr(LayerConfig, "__dataclass_fields__") and "use_routed_output_scale" in LayerConfig.__dataclass_fields__

    # 5. Verify SWA, QSA, Direct DCP, Prefill-Only HC-SP, gdn_tc hook & PCIe-IPC sync guard
    assert "NUM_SEGMENTS_PER_SEQ" in (site / "vllm/v1/attention/ops/triton_attention_helpers.py").read_text()
    assert "SPLIT_ACTIVE_WINDOW" in (site / "vllm/v1/attention/ops/triton_unified_attention.py").read_text()
    assert "_prefill_logits_cublas" in (qwen4 / "ops/qsa_indexer.py").read_text()
    assert "launch_paged_wmma" in (qwen4 / "ops/qsa.py").read_text()
    assert "want_wmma" in (qwen4 / "ops/qsa.py").read_text()
    assert "direct_sm75_dcp_workspace" in (qwen4 / "qsa.py").read_text()
    assert "and not use_prefill_config" not in (qwen4 / "qsa.py").read_text()
    assert "_fp8_lut(torch.device" in (qwen4 / "qsa.py").read_text()
    assert "_prefill_hc_gather" in (qwen4 / "model.py").read_text()
    assert "def compute_logits_local(" in (qwen4 / "model.py").read_text()
    mtp_src = (qwen4 / "mtp.py").read_text()
    assert "def get_top_tokens(" in mtp_src
    assert "hc_sequence_parallel=hc_sequence_parallel" in mtp_src, "Qwen4 MTP must forward hc_sequence_parallel"
    assert "def get_top_tokens(" in (site / "vllm/model_executor/models/qwen3_dflash.py").read_text()
    assert "get_sm75_config().draft_local_argmax" in (site / "vllm/v1/worker/gpu/spec_decode/speculator.py").read_text()
    assert "get_sm75_config().batch_sharded_sampling" in (site / "vllm/config/vllm.py").read_text()
    hm_src = (site / "vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py").read_text()
    assert "not current_platform.is_device_capability(75)" in hm_src, "SM75 EP must keep Humming indexed GEMM"
    assert 'self.w13_tuning_config = [\n                (lo, hi, {**config, "use_stream_k": False})' not in hm_src, (
        "NVFP4 w13 must keep stream_k enabled"
    )
    assert "SM75 GDN decode uses 16 state columns" in (fla_ops / "fused_sigmoid_gating.py").read_text()
    assert "sm75_gdn_tc.install()" in (site / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py").read_text()
    assert "gpu_sync_allowed" in (
        site / "vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py"
    ).read_text()
    assert "_dflash_window_lookup" in (
        site / "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py"
    ).read_text()
    qsa_paged_src = (qwen4 / "ops/qsa_sm75_paged.py").read_text()
    assert 'device="cpu"' not in qsa_paged_src and ".to(device)" not in qsa_paged_src, (
        "qsa_sm75_paged._fp8_lut must construct LUT on target device to avoid GPU<->CPU sync under VLLM_GPU_SYNC_CHECK=error"
    )
    qsa_src = (qwen4 / "qsa.py").read_text()
    assert "DFlash2-7" not in qsa_src, "qsa.py must not hardcode DFlash2-7 for SM75 NVFP4 QSA"
    assert "pc.tensor_parallel_size not in (4, 8)" in qsa_src, "qsa.py must allow TP4/TP8"
    assert "dcp_world_size in (2, 4)" in qsa_src, "qsa.py must allow DCP2/DCP4"
    idx_src = (qwen4 / "ops/qsa_indexer.py").read_text()
    assert "tp_group.world_size in (2, 4, 8)" in idx_src, "qsa_indexer.py must shard prefill across TP8"
    assert "sm75_qsa_relu_sum_4heads" in idx_src, "qsa_indexer.py missing fused FP16 relu+sum"
    kv_rep_src = (site / "vllm/v1/sm75_kv_report.py").read_text()
    assert "Unexpected indexer or DFlash2 KV group" not in kv_rep_src, (
        "sm75_kv_report.py must allow none / MTP / DFlash2 with NVFP4 QSA"
    )
    assert "expected_peers" in kv_rep_src, "sm75_kv_report.py must support dynamic DCP2/4 peers"
    sched_src = (site / "vllm/v1/core/sched/scheduler.py").read_text()
    assert "decode_context_parallel_size in (2, 4)" in sched_src
    assert "9216, 10240" in sched_src
    assert "_vllm_orig_num_experts_per_tok" in (site / "vllm/transformers_utils/config.py").read_text()

    # 6. Verify unified Humming FP8 Dense SM75 toggle & MoE token_alpha Eq. 4 equivalence
    humming_fp8_src = (site / "vllm/model_executor/kernels/linear/scaled_mm/humming.py").read_text()
    assert "humming_fp8_dense" in humming_fp8_src and "requires SM80+" not in humming_fp8_src
    from vllm.platforms import current_platform
    if current_platform.is_cuda():
        from vllm.model_executor.kernels.linear.scaled_mm.humming import HummingFP8ScaledMMLinearKernel
        assert HummingFP8ScaledMMLinearKernel.is_supported(75)[0] is True
        os.environ["VLLM_SM75_OVERRIDES"] = '{"humming_fp8_dense": false}'
        try:
            assert HummingFP8ScaledMMLinearKernel.is_supported(75)[0] is False
        finally:
            os.environ.pop("VLLM_SM75_OVERRIDES", None)

    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import apply_topk_norm_calibration_
    torch.manual_seed(0)
    logits = torch.randn((8, 256), dtype=torch.float32)
    probs = torch.softmax(logits, dim=-1)
    for r_k in (4, 16):
        top_p_r = probs.topk(r_k, dim=-1).values
        top_p_t = probs.topk(8, dim=-1).values
        ref_alpha = top_p_r.sum(dim=-1, keepdim=True) / top_p_t.sum(dim=-1, keepdim=True)
        w = top_p_r / top_p_r.sum(dim=-1, keepdim=True)
        w_ref = w * ref_alpha
        apply_topk_norm_calibration_(w, logits, r_k, 8, renormalize=True, scoring_func="softmax")
        assert (w - w_ref).abs().max().item() < 1e-6, f"token_alpha mismatch for r={r_k}"
    print("[OK] v0.1.8 Standard verification passed.")


def verify_ultra() -> None:
    verify_standard()
    assert Path("/opt/sm75-workbench/console/server.mjs").is_file()
    assert Path("/opt/sm75-workbench/console/public/card-rules.mjs").is_file()
    assert Path("/opt/vllm-sm75/runtime-entrypoint.py").is_file()
    assert Path("/opt/sm75-workbench/benchlocal-verifiers/host-broker").is_file()
    assert Path("/usr/local/bin/nvidia-pstated").is_file()
    assert Path("/opt/harness/node_modules/.bin/dsh").is_file()
    node_ver = subprocess.check_output(["node", "-v"], text=True).strip()
    assert node_ver == "v24.24.0", f"Unexpected node: {node_ver}"

    multi = json.loads(Path("/opt/sm75-workbench/profiles/qwen4-35b-a3b-multi.json").read_text(encoding="utf-8"))
    assert "--moe-backend" not in multi["args"], "Qwen4 card must not force --moe-backend marlin"
    assert "--enable-hc-sp" in multi["args"], "Qwen4 card missing --enable-hc-sp"
    assert "--enable-expert-parallel" in multi["args"], "Qwen4 TP4 card must default to EP4"
    assert "--hf-overrides" not in multi["args"], "Qwen4 card must default to k=8 (no hf_overrides)"
    add_idx = multi["args"].index("--additional-config")
    add_cfg = json.loads(multi["args"][add_idx + 1])
    assert add_cfg.get("gdn_prefill_backend") == "triton", f"Expected triton GDN backend for gdn_tc, got {add_cfg}"
    assert multi["env"].get("VLLM_SM75_PROFILE") == "auto", "Qwen4 card must use unified VLLM_SM75_PROFILE=auto"
    for obsolete in ("VLLM_SM75_PREFER_HUMMING", "VLLM_QWEN4_SM75_TUNING", "VLLM_SM75_GDN_TC", "VLLM_SM75_QSA_FLASHINFER_PREFILL"):
        assert obsolete not in multi["env"], f"Obsolete fragmented env still in card: {obsolete}"

    q38 = json.loads(Path("/opt/sm75-workbench/profiles/qwen38-27b-long.json").read_text(encoding="utf-8"))
    q38_add = json.loads(q38["args"][q38["args"].index("--additional-config") + 1])
    assert q38_add.get("gdn_prefill_backend") == "triton", f"Qwen3.8 card must enable triton/gdn_tc: {q38_add}"
    assert q38["env"].get("VLLM_SM75_PROFILE") == "auto", "Qwen3.8 card must set VLLM_SM75_PROFILE=auto"
    assert Path("/opt/sm75-workbench/console/public/speedtest-history-bridge.js").is_file()

    dash = Path("/opt/sm75-workbench/vllm/entrypoints/serve/instrumentator/dashboard.html").read_text(encoding="utf-8")
    assert "sm75-native-metrics-v3" in dash and "sm75_request_" not in dash
    header = Path("/opt/sm75-workbench/console/public/live-summary.js").read_text(encoding="utf-8")
    assert "sm75-native-metrics-v3" in header

    # Verify self-contained BenchLocal sandbox runtimes (Go, Rust, Chrome, agent-browser, Hermes venv, verifier user)
    verifiers_dir = Path("/opt/sm75-workbench/benchlocal-verifiers")
    runtime_lock = verifiers_dir / "runtime-lock.json"
    assert runtime_lock.is_file(), "Missing BenchLocal runtime-lock.json (install-runtime.py not executed)"
    lock_data = json.loads(runtime_lock.read_text(encoding="utf-8"))
    assets = lock_data["assets"]
    hermes_bin = Path("/opt/hermes-venv/bin/hermes")
    assert hermes_bin.is_file(), f"Missing Hermes CLI: {hermes_bin}"
    hermes_commit = subprocess.check_output(["git", "-C", "/opt/hermes-agent", "rev-parse", "HEAD"], text=True).strip()
    assert hermes_commit == lock_data["hermesCommit"], f"Hermes commit mismatch: {hermes_commit}"
    for prog, args, expected in (
        ("/usr/local/go/bin/go", ["version"], "go" + assets["go"]["version"]),
        ("/opt/sm75-bench/rust/bin/rustc", ["--version"], "rustc " + assets["rust"]["version"]),
        ("/usr/local/bin/agent-browser", ["--version"], "agent-browser " + assets["agent-browser"]["version"]),
        ("/opt/sm75-bench/chrome/chrome-linux64/chrome", ["--version"], assets["chrome"]["version"]),
    ):
        actual = subprocess.check_output([prog, *args], text=True).strip()
        assert expected in actual, f"Unexpected BenchLocal runtime version for {prog}: {actual}"
    chromium_alias = Path("/usr/bin/chromium")
    assert chromium_alias.is_symlink() and chromium_alias.resolve() == (verifiers_dir / "chromium-sandbox.sh").resolve(), (
        f"Invalid /usr/bin/chromium symlink: {chromium_alias}"
    )
    assert subprocess.run(["getent", "passwd", "10001"], stdout=subprocess.DEVNULL).returncode == 0, "Missing verifier uid 10001"
    print("[OK] v0.1.8 Ultra verification passed (including self-contained BenchLocal runtimes).")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("edition", choices=("standard", "ultra"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.edition == "standard":
        verify_standard()
    else:
        verify_ultra()


if __name__ == "__main__":
    main()
