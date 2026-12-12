#!/usr/bin/env python3
"""Install the flat, four-card profile lookup in the Ultra runtime entrypoint."""
import argparse
from pathlib import Path

# Keep lookup in the installed launcher. The copy of this build-time patcher
# is not needed at runtime. Only IDs present in the image can select a file.
LOOKUP = '''def _named_environment(identifier, env):
    """Separate the old Docker boot template's defaults from CLI overrides."""
    default = env.get("SM75_DEFAULT_PROFILE")
    if (not default or default == identifier or not env.get("MODEL")
            or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", default)):
        return env
    root = profile_root()
    for folder in (root.parent / "legacy-profiles", root):
        previous = folder / (default + ".json")
        if previous.is_file():
            break
    else:
        return env
    template = json.loads(previous.read_text(encoding="utf-8"))
    if template.get("id") != default or template.get("defaultModel") != env["MODEL"]:
        return env
    selected = env.copy()
    selected.pop("MODEL")
    args = template.get("args", [])
    for i, value in enumerate(args):
        if value == "--served-model-name" and i + 1 < len(args):
            served = args[i + 1]
        elif isinstance(value, str) and value.startswith("--served-model-name="):
            served = value.partition("=")[2]
        else:
            continue
        if served == selected.get("SERVED_MODEL_NAME"):
            selected.pop("SERVED_MODEL_NAME")
    return selected


def _profile_source(identifier, env):
    root = profile_root()
    name = identifier + ".json"
    legacy = root.parent / "legacy-profiles" / name
    # A legacy CLI ID always denotes its precise snapshot. A saved selection
    # on the equivalent visible card is not a substitute for that snapshot.
    if legacy.is_file():
        data = json.loads(legacy.read_text(encoding="utf-8"))
    else:
        card = root / name
        if not card.is_file():
            raise ValueError("Unknown profile ID: " + identifier)
        data = json.loads(card.read_text(encoding="utf-8"))
        saved = Path(env.get("SM75_CONSOLE_ROOT") or "/data") / "profiles.json"
        if saved.is_file():
            rows = json.loads(saved.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                raise ValueError("Expected a profiles.json array")
            matches = [row for row in rows if isinstance(row, dict) and row.get("id") == identifier]
            if len(matches) > 1:
                raise ValueError("Duplicate saved profile ID: " + identifier)
            if matches:
                # This is a fully expanded snapshot. Do not merge template
                # flags: disabled speculation or offload must stay disabled.
                data = matches[0]
    if not isinstance(data, dict) or data.get("id") != identifier:
        raise ValueError("Profile ID mismatch: " + identifier)
    args = data.get("args")
    if not isinstance(args, list) or not args or not isinstance(args[0], str) or not args[0]:
        raise ValueError("Missing profile model: " + identifier)
    if not isinstance(data.setdefault("env", {}), dict):
        raise ValueError("Invalid profile environment: " + identifier)
    return data


def load_profile(identifier, env):
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,47}', identifier):
        raise ValueError("Invalid profile ID")
    env = _named_environment(identifier, env)
    data = _profile_source(identifier, env)
    path = data["args"][0]
    default = data.get("defaultModel") if path == "${MODEL}" else path
    model = env.get("MODEL") or default
    if not isinstance(model, str) or not model:
        raise ValueError("Missing default model: " + identifier)
    draft = env.get("DRAFT_MODEL") or data.get("defaultDraftModel") or model + "/runtime/mtp-int4-g32"

    def expand(value):
        if isinstance(value, str):
            return value.replace("${MODEL}", model).replace("${DRAFT_MODEL}", draft)
        if isinstance(value, list):
            return [expand(v) for v in value]
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        return value

    data = expand(data)
    args = data["args"]
    if env.get("MODEL"):
        args[0] = model
    # A persisted external draft already has a concrete path. Only override
    # it when requested, never synthesize a draft for a built-in MTP method.
    if env.get("DRAFT_MODEL"):
        for i, item in enumerate(args):
            if item == "--speculative-config" and i + 1 < len(args):
                j, prefix, raw = i + 1, "", args[i + 1]
            elif isinstance(item, str) and item.startswith("--speculative-config="):
                j, prefix, raw = i, "--speculative-config=", item.partition("=")[2]
            else:
                continue
            spec = json.loads(raw) if isinstance(raw, str) else raw
            if (isinstance(spec, dict) and spec.get("method") in ("dflash", "dspark")
                    and spec.get("model") and spec["model"] != draft):
                spec["model"] = draft
                args[j] = prefix + json.dumps(spec, ensure_ascii=False, separators=(",", ":"))
    data["args"] = [v if isinstance(v, str) else json.dumps(v, ensure_ascii=False,
                    separators=(",", ":")) for v in args]
    return data

'''

PROFILE_FLAGS = '''    if argv[:1] == ["--profile"]:
        if len(argv) < 2 or not argv[1]:
            raise ValueError("--profile requires an ID")
        identifier, argv = argv[1], argv[2:]
    elif argv and argv[0].startswith("--profile="):
        identifier, argv = argv[0].partition("=")[2], argv[1:]
        if not identifier:
            raise ValueError("--profile requires an ID")
'''


def patched(text):
    if LOOKUP in text and PROFILE_FLAGS in text:
        return text
    start = "def load_profile(identifier, env):"
    end = "def resolve(argv, env):"
    old = """    if argv[:1]==['--profile']:
        if len(argv)<2:raise ValueError('--profile requires an ID')
        identifier=argv[1];argv=argv[2:]
"""
    for anchor in (start, end, old,
                   "data=json.loads((profile_root()/(identifier+'.json')).read_text(encoding='utf-8'))"):
        if text.count(anchor) != 1:
            raise ValueError("Incompatible runtime entrypoint: " + anchor[:60])
    text = text[:text.index(start)] + LOOKUP + text[text.index(end):]
    text = text.replace(old, PROFILE_FLAGS, 1)
    layout = "        data['env']={k:env.get(k,v) for k,v in data['env'].items()}"
    launch = "    data=resolve(sys.argv[1:],env)"
    if text.count(layout) != 1 or text.count(launch) != 1:
        raise ValueError("Incompatible runtime environment handoff")
    text = text.replace(layout, """        # A global boot layout may be for a different model family.
        data['env'] = {k: v if k == "VLLM_KV_CACHE_LAYOUT" else env.get(k, v)
                       for k, v in data['env'].items()}""", 1)
    return text.replace(launch, launch + """
    if data["id"] != "docker-startup":
        env = _named_environment(data["id"], env)
        if "VLLM_KV_CACHE_LAYOUT" in data["env"]:
            env["VLLM_KV_CACHE_LAYOUT"] = data["env"]["VLLM_KV_CACHE_LAYOUT"]""", 1)


def patch(path):
    original = path.read_text(encoding="utf-8")
    updated = patched(original)
    compile(updated, str(path), "exec")
    if updated != original:
        path.write_text(updated, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("entrypoint", type=Path)
    patch(cli.parse_args().entrypoint)
