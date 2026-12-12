#!/usr/bin/env bash
# Optional Ultra inference entrypoint: --entrypoint sm75-serve IMAGE agent|long.
# The workbench remains the image default.
set -euo pipefail
case "${1:-}" in
  agent|long)
    root=/opt/vllm-sm75/legacy-profiles
    if [[ ! -d "$root" ]]; then root=/opt/vllm-sm75/profiles; fi
    profile="$root/qwen4-35b-a3b-nvfp4-tp4-dflash2-nvfp4kv-$1.json";;
  *) echo 'Provide agent or long' >&2; exit 2;;
esac
exec python3 - "$profile" <<'PY'
import json, os, sys
from pathlib import Path
p = json.loads(Path(sys.argv[1]).read_bytes())
assert p["id"] == Path(sys.argv[1]).stem
model = os.environ.get("MODEL", p["defaultModel"])
draft = os.environ.get("DRAFT_MODEL", p["defaultDraftModel"])
args = [x.replace("${MODEL}", model).replace("${DRAFT_MODEL}", draft) for x in p["args"]]
for key, value in p["env"].items():
    os.environ[key] = value
if "SM75_BIND_HOST" in os.environ:
    args[args.index("--host") + 1] = os.environ["SM75_BIND_HOST"]
if "SM75_BIND_PORT" in os.environ:
    args[args.index("--port") + 1] = str(int(os.environ["SM75_BIND_PORT"]))
os.execvp("vllm", ["vllm", "serve", *args])
PY
