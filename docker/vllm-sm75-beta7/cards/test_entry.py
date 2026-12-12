#!/usr/bin/env python3
"""Exercise CLI and Ultra launch handoff without touching any running service."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch as mock_patch

from patch_entry import patch

# Test fixtures use explicit IDs. The launcher uses the installed files directly.
CASES = {
    "qwen4-35b-a3b-long": "qwen4-35b-a3b-nvfp4-tp4-dflash2-nvfp4kv-long",
    "qwen4-35b-a3b-multi": "qwen4-35b-a3b-fp8-tp4-dflash2-256k",
    "qwen38-27b-long": "qwen38-27b-fp8-tp4-dflash2-256k",
    "qwen38-27b-multi": "qwen38-27b-fp8-tp4-dspark-192k",
}


def invoke(runtime, argv, env):
    class Launched(Exception):
        pass

    with mock_patch.dict(os.environ, {"SM75_EDITION": "ultra", **env}, clear=True), \
         mock_patch.object(sys, "argv", ["runtime-entrypoint.py", *argv]), \
         mock_patch.object(os, "execvpe", side_effect=Launched) as launch:
        try:
            runtime["main"]()
        except Launched:
            pass
        launch.assert_called_once()
        binary, args, state = launch.call_args.args
        assert binary == "/usr/local/bin/node" and args[-1].endswith("/console/server.mjs")
        return state


def reject(func, *args):
    try:
        func(*args)
    except ValueError:
        return
    raise AssertionError("Invalid launch configuration was accepted")


def fixture(entrypoint, legacy, profiles, tmp):
    app = tmp / "runtime-entrypoint.py"
    app.write_bytes(entrypoint.read_bytes())
    patch(app)
    once = app.read_bytes()
    patch(app)
    assert once == app.read_bytes()
    runtime = {"__name__": "launcher", "__file__": str(app)}
    exec(compile(once, str(app), "exec"), runtime)
    card_root = tmp / "profiles"
    legacy_root = tmp / "legacy-profiles"
    card_root.mkdir()
    legacy_root.mkdir()
    runtime["profile_root"] = lambda: card_root
    for path in legacy.glob("*.json"):
        (legacy_root / path.name).write_bytes(path.read_bytes())
    old = {f.stem: json.loads(f.read_bytes()) for f in legacy_root.glob("*.json")}
    assert len(old) == 14
    for card, source in CASES.items():
        if profiles:
            data = (profiles / (card + ".json")).read_bytes()
        else:
            data = json.dumps(dict(old[source], id=card)).encode()
        (card_root / (card + ".json")).write_bytes(data)
    env = {"SM75_CONSOLE_ROOT": str(tmp)}
    resolve = runtime["resolve"]
    current = "qwen4-35b-a3b-multi"
    default = CASES[current]
    for path in (*legacy_root.glob("*.json"), *card_root.glob("*.json")):
        item = json.loads(path.read_bytes())
        expected = [a.replace("${MODEL}", item["defaultModel"]).replace(
            "${DRAFT_MODEL}", item.get("defaultDraftModel", "")) for a in item["args"]]
        for argv, params in [
            (["--profile", path.stem], env),
            (["vllm", "serve", "--profile=" + path.stem], env),
            ([], {**env, "SM75_PROFILE": path.stem}),
        ]:
            profile = resolve(argv, params)
            assert profile["id"] == path.stem and profile["args"] == expected
            assert profile["env"] == item["env"]
        boot = invoke(runtime, ["--profile", path.stem], env)
        assert json.loads(boot["SM75_LAUNCH_PROFILE"])["args"] == expected
    stock = resolve(["--profile", default], env)
    docker = dict(env, SM75_DEFAULT_PROFILE=default, MODEL=stock["args"][0],
                  SERVED_MODEL_NAME=stock["args"][stock["args"].index("--served-model-name") + 1],
                  VLLM_KV_CACHE_LAYOUT="BLNHC")
    target = "qwen38-27b-multi"
    target_profile = resolve(["--profile", target], env)
    for flags, settings in ((["--profile", target], docker), ([], dict(docker, SM75_PROFILE=target))):
        forwarded = invoke(runtime, flags, settings)
        chosen = json.loads(forwarded["SM75_LAUNCH_PROFILE"])
        assert chosen["args"] == target_profile["args"]
        assert "MODEL" not in forwarded and "SERVED_MODEL_NAME" not in forwarded
        assert forwarded["SM75_DEFAULT_PROFILE"] == default
        assert chosen["env"]["VLLM_KV_CACHE_LAYOUT"] == forwarded["VLLM_KV_CACHE_LAYOUT"] == "LBNHC"
    custom = invoke(runtime, ["--profile", target],
                    dict(docker, MODEL="/custom/path", SERVED_MODEL_NAME="custom"))
    assert custom["MODEL"] == "/custom/path" and custom["SERVED_MODEL_NAME"] == "custom"
    assert json.loads(custom["SM75_LAUNCH_PROFILE"])["args"][0] == "/custom/path"
    assert "SM75_LAUNCH_PROFILE" not in invoke(runtime, [], docker)
    assert invoke(runtime, [], docker)["MODEL"] == docker["MODEL"]
    source = resolve(["--profile", "qwen4-35b-a3b-nvfp4-tp4-dflash2-nvfp4kv-agent"], env)
    source.update(id=current, notes={"frozen": True})
    source.pop("defaultModel")
    source["args"][0] = "/models/saved"
    source["args"].extend(["--unknown-opt", "a", "b"])
    source["env"]["SAVED_EXTENSION"] = "kept"
    file = tmp / "profiles.json"
    contents = json.dumps([source, {**source, "id": default}]).encode()
    file.write_bytes(contents)
    assert resolve(["--profile", current], env) == source
    assert resolve(["--profile", default], env) == stock
    assert resolve(["--profile", default], {**env, "SM75_PROFILE": current}) == stock
    launched = invoke(runtime, [], {**env, "SM75_PROFILE": current})
    assert json.loads(launched["SM75_LAUNCH_PROFILE"])["args"] == source["args"]
    edited = resolve(["serve", "--profile", current, "--max-num-seqs=4",
                      "--no-enable-prefix-caching", "--prefill-cost-coefficients", "1", "2"],
                     {**env, "MODEL": "/models/custom", "DRAFT_MODEL": "/models/draft"})
    a = edited["args"]
    assert a[0] == "/models/custom"
    assert "--max-num-seqs" not in a and "--max-num-seqs=4" in a
    assert "--enable-prefix-caching" not in a and "--no-enable-prefix-caching" in a
    assert a.count("--prefill-cost-coefficients") == 1 and a[-2:] == ["1", "2"]
    assert json.loads(a[a.index("--speculative-config")+1])["model"] == "/models/draft"
    assert file.read_bytes() == contents
    plain = json.loads(json.dumps(source))
    for flag in ("--speculative-config", "--kv-offloading-size", "--kv-offloading-backend"):
        i = plain["args"].index(flag)
        del plain["args"][i:i+2]
    plain.pop("defaultDraftModel", None)
    file.write_text(json.dumps([plain]))
    assert resolve(["--profile", current], docker) == plain
    assert json.loads(invoke(runtime, ["--profile", current], docker)["SM75_LAUNCH_PROFILE"])["args"] == plain["args"]
    file.write_bytes(contents)
    raw = ["some/model", "--host", "127.0.0.1", "--some-option=1"]
    assert resolve(["vllm", "serve", *raw], env)["args"] == raw
    assert invoke(runtime, [], {**env, "SM75_DEFAULT_PROFILE": default})["SM75_DEFAULT_PROFILE"] == default
    assert "SM75_LAUNCH_PROFILE" not in invoke(runtime, [], {**env, "SM75_DEFAULT_PROFILE": current})
    boot = json.dumps(stock)
    assert invoke(runtime, [], {**env, "SM75_LAUNCH_PROFILE": boot})["SM75_LAUNCH_PROFILE"] == boot
    reject(invoke, runtime, ["--profile", current, "--api-key", "invalid"], env)
    for bad in ("../invalid", "nonexistent", ""):
        reject(resolve, ["--profile", bad], env)
    for broken in ({}, [source, source], [{"id": current, "args": []}]):
        file.write_text(json.dumps(broken))
        reject(resolve, ["--profile", current], env)
        assert resolve(["--profile", default], env) == stock
    print("14 legacy aliases, 4", "installed" if profiles else "fixture",
          "cards, CLI overrides, saved settings and Ultra handoff passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entrypoint", type=Path)
    parser.add_argument("--legacy", type=Path, default=Path(__file__).resolve().parents[1] / "profiles")
    parser.add_argument("--profiles", type=Path, help="Directory of the four generated card templates")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="sm75-entry-") as temp:
        fixture(args.entrypoint, args.legacy, args.profiles, Path(temp))
