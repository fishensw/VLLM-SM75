#!/usr/bin/env python3
"""Launch a four-client NVFP4 KV engine using the installed beta7 Ultra."""
import argparse
import json
import os
from pathlib import Path

CARD = "qwen4-35b-a3b-nvfp4-tp4-dflash2-nvfp4kv-agent"
LIMITS = {4096: 1920, 5376: 1280}


def config(template, batch, host, port):
    data = json.loads(template.read_bytes())
    argv = list(data["args"])
    if data["id"] != CARD or "--long-prefill-token-threshold" in argv:
        raise ValueError("Expected the stock beta7 NVFP4 KV Agent card")

    def pos(key):
        if argv.count(key) != 1:
            raise ValueError(key)
        return argv.index(key) + 1

    for flag, want in {"--kv-cache-dtype": "nvfp4", "--max-model-len": "-1",
                       "--max-num-seqs": "2", "--max-num-batched-tokens": "4096",
                       "--tensor-parallel-size": "4", "--decode-context-parallel-size": "2",
                       "--prefill-context-parallel-size": "1", "--gpu-memory-utilization": "0.91",
                       "--kv-offloading-size": "16"}.items():
        if argv[pos(flag)] != want:
            raise ValueError(f"Unexpected beta7 setting for {flag}")
    spec = json.loads(argv[pos("--speculative-config")])
    if (spec["method"], spec["num_speculative_tokens"], spec["kv_cache_dtype"]) != (
            "dflash", 7, "float16"):
        raise ValueError("Expected DFlash2-7 with FP16 draft KV")
    model = os.environ.get("MODEL", data["defaultModel"])
    draft = os.environ.get("DRAFT_MODEL", data["defaultDraftModel"])
    argv[pos("--max-num-seqs")] = "4"
    argv[pos("--max-num-batched-tokens")] = str(batch)
    argv += ["--long-prefill-token-threshold", str(LIMITS[batch])]
    argv[pos("--host")] = host
    argv[pos("--port")] = str(port)
    argv = [x.replace("${MODEL}", model).replace("${DRAFT_MODEL}", draft) for x in argv]
    env = dict(data["env"], SM75_FOUR_WAY_PREFILL="1", SM75_FP8_WINDOWS="1",
               VLLM_GPU_SYNC_CHECK="error")
    return {"argv": ["serve", *argv], "env": env}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, choices=LIMITS, default=5376,
                   help="5376 for steadier streaming or 4096 for more KV space")
    p.add_argument("--host", default=os.getenv("SM75_BIND_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.getenv("SM75_BIND_PORT", "8000")))
    p.add_argument("--show", action="store_true", help="Print resolved profile settings and exit")
    opts = p.parse_args()
    if not 0 < opts.port < 65536:
        p.error("Invalid TCP port")
    template = Path("/opt/vllm-sm75/legacy-profiles") / f"{CARD}.json"
    if not template.exists():
        template = Path("/opt/vllm-sm75/profiles") / f"{CARD}.json"
    if opts.show and not template.exists():
        template = Path(__file__).resolve().parent / "profiles" / f"{CARD}.json"
    settings = config(template, opts.batch, opts.host, opts.port)
    if opts.show:
        print(json.dumps(settings, indent=2))
        return
    os.environ.update(settings["env"])
    os.execvp("vllm", ["vllm", *settings["argv"]])


if __name__ == "__main__":
    main()
