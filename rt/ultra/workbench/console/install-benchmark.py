"""Download and stage pinned upstream gengchaogit/llm_speedtest v3.5.0 assets."""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

PROJECT = 'gengchaogit/llm_speedtest'
VERSION = '3.5.0'
COMMIT = '1409c9942847f57f593c8411978bba96cae72913'

UPSTREAM_FILES = (
    ('llm_test_backend.py', 'python/llm_test_backend.py', 1024),
    ('LLM_Speed_Test_v3_Python_Backend.html', 'python/LLM_Speed_Test_v3_Python_Backend.html', 1024),
    ('LLM_Speed_Test_v3_Leaderboard.html', 'LLM_Speed_Test_v3_Leaderboard.html', 1024),
)

VENDOR_FILES = (
    (
        'vendor/chart.umd.min.js',
        (
            'https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js',
            'https://unpkg.com/chart.js@4.4.1/dist/chart.umd.min.js',
        ),
        10000,
    ),
    (
        'vendor/html2canvas.min.js',
        (
            'https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js',
            'https://unpkg.com/html2canvas@1.4.1/dist/html2canvas.min.js',
        ),
        10000,
    ),
)


def _fetch_url(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(
        url,
        headers={'User-Agent': f'VLLM-SM75-RT-Installer/{VERSION}'},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_with_fallback(
    urls: tuple[str, ...],
    min_bytes: int,
    *,
    reject_html: bool = False,
    retries: int = 3,
) -> bytes:
    last_err: Exception | None = None
    for url in urls:
        for attempt in range(1, retries + 1):
            try:
                data = _fetch_url(url)
                if len(data) < min_bytes:
                    raise ValueError(f'Downloaded payload too small ({len(data)} bytes < {min_bytes}) from {url}')
                if reject_html:
                    head = data[:256].lstrip().lower()
                    if head.startswith(b'<!doctype html') or head.startswith(b'<html'):
                        raise ValueError(f'Unexpected HTML error page from {url}')
                return data
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(min(2 * attempt, 5))
    raise RuntimeError(f'Failed to download asset from {urls}: {last_err}')


def _write_atomic(dest: pathlib.Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + '.tmp')
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description='Install pinned gengchaogit/llm_speedtest v3.5.0 and vendored JS libraries.',
    )
    parser.add_argument('target_dir', help='Target directory for staged llm_speedtest assets')
    parser.add_argument(
        '--no-pip',
        action='store_true',
        help='Skip pip install into <target_dir>/deps (use preinstalled venv instead)',
    )
    args = parser.parse_args(argv)

    root = pathlib.Path(args.target_dir)
    root.mkdir(parents=True, exist_ok=True)
    skip_pip = args.no_pip or os.environ.get('SM75_SKIP_PIP', '').strip() == '1'

    file_hashes: dict[str, str] = {}
    for local_rel, repo_rel, min_bytes in UPSTREAM_FILES:
        urls = (
            f'https://raw.githubusercontent.com/{PROJECT}/{COMMIT}/{repo_rel}',
            f'https://cdn.jsdelivr.net/gh/{PROJECT}@{COMMIT}/{repo_rel}',
        )
        data = _download_with_fallback(
            urls,
            min_bytes=min_bytes,
            reject_html=local_rel.endswith('.py'),
        )
        _write_atomic(root / local_rel, data)
        file_hashes[local_rel] = hashlib.sha256(data).hexdigest()

    for local_rel, urls, min_bytes in VENDOR_FILES:
        data = _download_with_fallback(urls, min_bytes=min_bytes, reject_html=True)
        _write_atomic(root / local_rel, data)
        file_hashes[local_rel] = hashlib.sha256(data).hexdigest()

    if not skip_pip:
        subprocess.run(
            [
                sys.executable,
                '-m',
                'pip',
                'install',
                '--disable-pip-version-check',
                '--no-cache-dir',
                '--target',
                str(root / 'deps'),
                'slowapi==0.1.9',
                'h2',
            ],
            check=True,
        )

    manifest = {
        'project': PROJECT,
        'version': VERSION,
        'commit': COMMIT,
        'original_ui': 1,
        'sha256': file_hashes['llm_test_backend.py'],
        'files': file_hashes,
    }
    _write_atomic(root / 'manifest.json', (json.dumps(manifest, indent=2) + '\n').encode('utf-8'))
    print('测试组件部署完成', flush=True)


if __name__ == '__main__':
    main()
