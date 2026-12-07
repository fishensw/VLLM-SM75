"""CPU-only contract tests for the vLLM 0.33.0 + FlashStates + SM75 stack."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BASH = (
    "C:/Program Files/Git/bin/bash.exe"
    if os.name == "nt" and Path("C:/Program Files/Git/bin/bash.exe").exists()
    else shutil.which("bash")
)


class FlashStatesSM75Contract(unittest.TestCase):
    def test_flashstates_recipe_isolated_from_production(self):
        production = (ROOT / "docker/Dockerfile").read_text(encoding="utf-8")
        experimental = (ROOT / "docker/Dockerfile.flashstates-sm75").read_text(
            encoding="utf-8"
        )
        self.assertIn("v0.30.0", production)
        self.assertIn("v0.33.0", experimental)
        self.assertIn("install_flashstates_overlay.py", experimental)
        self.assertIn("install_sm75_v033_overlay.py", experimental)
        self.assertIn("vllm/vllm-openai:v0.33.0@sha256:", experimental)
        self.assertIsNone(re.search(r"(?<!\d)10(?:\.\d{1,3}){3}(?!\d)", experimental))

    def test_flashstates_dockerfile_copied_inputs_exist(self):
        text = (ROOT / "docker/Dockerfile.flashstates-sm75").read_text(encoding="utf-8")
        text = text.replace("\\\n", " ")
        for line in text.splitlines():
            if line.startswith("COPY ") and "--from=" not in line:
                for source in line.split()[1:-1]:
                    self.assertTrue((ROOT / source).exists(), source)

    def test_flashstates_manifest_sources_are_complete(self):
        root = ROOT / "docker/flashstates-sm75"
        manifest = (root / "vllm_overlay.txt").read_text(encoding="utf-8").splitlines()
        source = root / "flashstate-vllm"
        paths = [
            line.split(maxsplit=1)[1].removeprefix("vllm/")
            for line in manifest
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertEqual(len(paths), 62)
        for path in paths:
            self.assertTrue((source / path).is_file(), path)

    def test_sm75_v033_overlay_clean_and_valid_python(self):
        root = ROOT / "docker/flashstates-sm75/sm75-overlay"
        files = [
            p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts
        ]
        self.assertEqual(len(files), 31)
        for path in files:
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("<<<<<<<", content, str(path))
            self.assertNotIn(">>>>>>>", content, str(path))
            if path.suffix == ".py":
                ast.parse(content, filename=str(path))

    def test_v033_installer_restores_dflash_worker_layer_hook(self):
        installer = (ROOT / "docker/helpers/install_sm75_v033_overlay.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("def get_draft_attn_layer_names(self) -> list[str]:", installer)
        self.assertIn('getattr(speculator, "draft_attn_layer_names", ())', installer)
        self.assertIn("vllm.envs_sm75.apply()", installer)

    def test_flash_qla_sm75_supports_prefill_checkpoint_export(self):
        fused = (ROOT / "vllm/third_party/flash_qla_sm75/fused_fwd.py").read_text(
            encoding="utf-8"
        )
        cuda_src = (
            ROOT / "vllm/third_party/flash_qla_sm75/csrc/gdn_forward.cu"
        ).read_text(encoding="utf-8")
        for sym in ("checkpoint_offsets", "checkpoint_rows", "checkpoint_state"):
            self.assertIn(sym, fused)
            self.assertIn(sym, cuda_src)

    @unittest.skipUnless(BASH and Path(BASH).exists(), "Bash required")
    def test_run_flashstates_script_constructs_verified_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fake = directory / "docker"
            fake.write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "${1:-}" == "image" && "${2:-}" == "inspect" ]]; then exit 0; fi\n'
                'if [[ "${1:-}" == "ps" ]]; then exit 0; fi\n'
                'printf "%s\\n" "$@" >> "$COMMAND_LOG"\n',
                encoding="utf-8",
            )
            fake.chmod(0o755)
            logfile = directory / "calls"
            env = {
                **os.environ,
                "PATH": str(directory) + os.pathsep + os.environ["PATH"],
                "COMMAND_LOG": logfile.as_posix(),
                "VLLM_API_KEY": "synthetic-test-key",
                "VLLM_SM75_CACHE_ROOT": "/tmp/sm75-flashstates-test-cache",
                "SKIP_MEM_CHECK": "1",
            }
            result = subprocess.run(
                [BASH, str(ROOT / "docker/run-flashstates.sh"), "start"],
                env=env,
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            args = logfile.read_text(encoding="utf-8").splitlines()
            for expected in (
                "vllm-sm75:v0.33.0-flashstates-sm75",
                "24g",
                "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
                "flashqla_sm75",
                "fp8_e4m3",
                "--enable-prefix-caching",
                "--mamba-frontier-checkpoint",
                "--mamba-prefill-export",
                "--prefix-cache-eviction",
                "gds",
                "--prefill-cost-coefficients",
                "2.230e-5",
                "4.34e-6",
                "--prefix-cache-leaf-last",
                "--prefix-cache-leaf-idle-seconds",
                "60",
                "--max-model-len",
                "262144",
                "--reasoning-parser",
                "qwen3",
                "--tool-call-parser",
                "qwen3_xml",
                "--enable-prompt-tokens-details",
            ):
                self.assertIn(expected, args)
            spec = json.loads(args[args.index("--speculative-config") + 1])
            self.assertEqual(spec["method"], "mtp")
            self.assertEqual(spec["num_speculative_tokens"], 5)
            self.assertTrue(spec["truncate_acceptance_at_stop"])
            self.assertTrue(spec["disable_eagle_block_drop"])


if __name__ == "__main__":
    unittest.main()
