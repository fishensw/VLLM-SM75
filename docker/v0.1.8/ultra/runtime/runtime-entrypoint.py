#!/usr/bin/env python3
"""Shared model profile launcher; raw vLLM arguments remain fully supported."""
from pathlib import Path
import json, os, re, sys

def profile_root():
    installed=Path('/opt/vllm-sm75/profiles')
    return installed if installed.is_dir() else Path(__file__).resolve().parents[2]/'ultra/source/profiles'

def _named_environment(identifier, env):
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

def resolve(argv, env):
    argv=list(argv)
    if argv[:2]==['vllm','serve']:argv=argv[2:]
    elif argv[:1]==['serve']:argv=argv[1:]
    identifier=env.get('SM75_PROFILE','')
    if argv[:1] == ["--profile"]:
        if len(argv) < 2 or not argv[1]:
            raise ValueError("--profile requires an ID")
        identifier, argv = argv[1], argv[2:]
    elif argv and argv[0].startswith("--profile="):
        identifier, argv = argv[0].partition("=")[2], argv[1:]
        if not identifier:
            raise ValueError("--profile requires an ID")
    if identifier:
        data=load_profile(identifier,env)
        # Explicit CLI groups replace the preset's matching option. Preserve
        # multi-value arguments instead of guessing the vLLM parser's arity.
        groups=[]
        for arg in argv:
            if arg.startswith('--'):
                groups.append([arg])
            elif groups:
                groups[-1].append(arg)
            else:
                raise ValueError('Use MODEL to change a named profile model path')
        for group in groups:
            flag=group[0].split('=',1)[0]
            opposed='--'+flag[5:] if flag.startswith('--no-') else '--no-'+flag[2:]
            old=data['args']; keep=[old[0]]; i=1
            while i<len(old):
                if old[i].split('=',1)[0] in (flag,opposed):
                    i+=1
                    while i<len(old) and not old[i].startswith('--'):i+=1
                else:keep.append(old[i]);i+=1
            data['args']=keep+group
        # Template kernel values are defaults; explicitly supplied Docker
        # environment values must reach Standard and the Ultra profile alike.
        # A global boot layout may be for a different model family.
        data['env'] = {k: v if k == "VLLM_KV_CACHE_LAYOUT" else env.get(k, v)
                       for k, v in data['env'].items()}
        return data
    return {'id':'docker-startup','name':'Docker 启动参数','format':'custom','args':argv,'env':{}}

def main():
    if os.environ.get('SM75_BENCHLOCAL_ROLE'):
        import runpy
        runpy.run_path(str(Path(__file__).with_name('benchlocal-entrypoint.py')), run_name='__main__')
        return
    env=dict(os.environ); edition=env.get('SM75_EDITION','standard')
    if edition=='ultra':env.setdefault('SM75_CONSOLE_ROOT','/data')
    supplied=bool(sys.argv[1:] or env.get('SM75_PROFILE'))
    if edition=='ultra' and not supplied:
        os.execvpe('/usr/local/bin/node',['node','/opt/sm75-workbench/console/server.mjs'],env)
    data=resolve(sys.argv[1:],env)
    if data["id"] != "docker-startup":
        env = _named_environment(data["id"], env)
        if "VLLM_KV_CACHE_LAYOUT" in data["env"]:
            env["VLLM_KV_CACHE_LAYOUT"] = data["env"]["VLLM_KV_CACHE_LAYOUT"]
    args=data['args']
    if edition=='ultra' and args and not any(a in ('-h','--help','--version') for a in args):
        if any(a=='--api-key' or a.startswith('--api-key=') for a in args):
            raise ValueError('Set VLLM_API_KEY as an environment variable for Ultra')
        def value(flag,default):
            result=default
            for i,a in enumerate(args):
                if a==flag and i+1<len(args):result=args[i+1]
                elif a.startswith(flag+'='):result=a.partition('=')[2]
            return result
        port=int(value('--port',8000));tp=int(value('--tensor-parallel-size',1))
        if not 1024<=port<=65535 or not 1<=tp<=256:raise ValueError('Invalid port or tensor parallel size')
        data.setdefault('power',{'mode':'pstate','idleSeconds':1,'util':5,'confirm':60,'low':8,'high':16,'poll':5,'gpus':','.join(map(str,range(tp)))})
        data.update(backend='native',port=port,cacheRoot=env.get('SM75_CACHE_ROOT','/data/cache'),binds=[])
        env['SM75_LAUNCH_PROFILE']=json.dumps(data,ensure_ascii=False)
        os.execvpe('/usr/local/bin/node',['node','/opt/sm75-workbench/console/server.mjs'],env)
    # Template defaults belong to this engine, not to the Ultra manager or its
    # model download jobs. The manager applies data.env when it starts the model.
    for key,value in data['env'].items():env.setdefault(key,str(value))
    if env.get('LMCACHE_ENABLED','').lower() in ('1','true','yes','on'):
        os.execvpe('/opt/vllm-sm75/lmcache-entrypoint.sh',['lmcache-entrypoint.sh',*args],env)
    import runpy
    cpu = runpy.run_path(str(Path(__file__).with_name('cpu-kv-check.py')))
    args = cpu['apply_cpu_environment'](args, env)
    cpu['check'](args, {})
    if env.get('POWER_MODE')=='pstate':
        for field,key in [('idleSeconds','PSTATE_IDLE_TIMEOUT'),('gpus','PSTATE_GPUS')]:
            if field in data.get('power',{}):env.setdefault(key,str(data['power'][field]))
        os.execvpe('/opt/vllm-sm75/pstate-entrypoint.sh',['pstate-entrypoint.sh',*args],env)
    os.execvpe('vllm',['vllm','serve',*args],env)

if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError,json.JSONDecodeError) as exc:
        print(f'Model launch configuration error: {exc}',file=sys.stderr);sys.exit(2)
