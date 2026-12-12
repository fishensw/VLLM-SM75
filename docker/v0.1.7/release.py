"""v0.1.7 release checks. The Ultra stamp runs only while building an image."""
import argparse
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
CONSOLE = Path('/opt/sm75-workbench/console')
SIDEBAR = '89db0e9e74c980a3f72dd95367fbb788a7866a0ac7d8c0a820f12c96e974261b'
BRAND = '1dc5324daff67999a1d79ddd611764549c94fc2ed0909a2d959878b504d59e82'
CARDS = {f'{family}-{mode}' for family in ('qwen4-35b-a3b', 'qwen38-27b')
         for mode in ('long', 'multi')}


def check(condition, context):
    if not condition:
        raise RuntimeError(context)


def engine():
    for name, version in [('vllm', '0.35.0'), ('flashinfer-python', '0.7.6.post1'),
                          ('flashinfer-cubin', '0.7.6.post1')]:
        check(md.version(name) == version, name)
    site = Path(md.distribution('vllm').locate_file(''))
    records = (HERE / 'engine.sha256').read_text().splitlines()
    check(len(records) == 16, "Missing inference sources")
    for record in records:
        digest, rel = record.split()
        data = (site / rel).read_bytes()
        check(hashlib.sha256(data).hexdigest() == digest, f"Unexpected engine file {rel}")
        compile(data, rel, 'exec')
    for name, only in [('flash_qla_legacy_gdn.so', True),
                       ('vllm/_C_stable_libtorch.abi3.so', False),
                       ('vllm/_moe_C_stable_libtorch.abi3.so', False)]:
        import re
        output = subprocess.check_output(['cuobjdump', '--list-elf', site / name], text=True)
        arch = set(re.findall(r'sm_\d+[af]?', output))
        check('sm_75' in arch and (not only or len(arch) == 1), f'{name}: {arch}')
    print('PASS vLLM, FlashInfer, 16 source digests, SM75 cubins')


def stamp():
    pkg = CONSOLE / 'package.json'
    meta = json.loads(pkg.read_bytes())
    check(meta['name'] == 'sm75-local-console', 'Wrong workbench')
    meta['version'] = '0.1.7'
    pkg.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
    for file, pairs in {
        'public/app.js': [('0.1.7-beta-debug-20260930', '0.1.7')],
        'server.mjs': [('vLLM 0.35.0 / SM75 beta7', 'vLLM 0.35.0 / SM75 v0.1.7'),
                       ('vllm-sm75:v0.1.7-beta2', 'vllm-sm75:v0.1.7')],
        'config.mjs': [('vllm-sm75:v0.1.7-beta2', 'vllm-sm75:v0.1.7')],
        'public/index.html': [('sm75-four-cards-v1', 'sm75-v0.1.7')],
    }.items():
        path = CONSOLE / file
        text = path.read_text()
        for old, new in pairs:
            check(old in text, 'Unexpected console input: ' + file)
            text = text.replace(old, new)
        path.write_text(text)


def workbench():
    check(json.loads((CONSOLE / 'package.json').read_bytes())['version'] == '0.1.7', 'Console')
    check('SM75 v0.1.7' in (CONSOLE / 'server.mjs').read_text(), 'BenchLocal version')
    check(subprocess.check_output(['node', '-v'], text=True).strip() == 'v24.24.0', 'Node')
    mods = Path('/opt/harness/node_modules')
    check(json.loads((mods / '@deepseek-ai/dsh/package.json').read_bytes())['version']
          == '0.2.2-rc.5', 'DSH')
    for file, expected in [(mods / '@deepseek-ai/dsh-client-ui-sidebar/lib/client.js', SIDEBAR),
                           (mods / 'sm75-brand/lib/client.js', BRAND),
                           (CONSOLE / 'plugins/sm75-brand/lib/client.js', BRAND)]:
        check(hashlib.sha256(file.read_bytes()).hexdigest() == expected, str(file))
    for folder, count in [('profiles', 4), ('legacy-profiles', 14)]:
        left = {f.stem: f.read_bytes() for f in (CONSOLE.parent / folder).glob('*.json')}
        right = {f.stem: f.read_bytes() for f in (Path('/opt/vllm-sm75') / folder).glob('*.json')}
        check(left == right and len(left) == count, folder)
        check(all(json.loads(v)['id'] == k for k, v in left.items()), 'Profile identity')
        if folder == 'profiles':
            check(set(left) == CARDS, 'Missing scene')
    print('PASS DSH sidebar and both plugin copies, four cards, 14 legacy IDs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('edition', choices=['ultra', 'standard'])
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    engine()
    if args.edition == 'ultra':
        if not args.verify:
            stamp()
        workbench()
