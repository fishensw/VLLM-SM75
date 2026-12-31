"""Launch upstream llm_speedtest unchanged; adapt only local engine auth and bind."""
import importlib.util
import ipaddress
import os
import pathlib
import socket
import struct
import subprocess
import sys


def _engine_key() -> str:
    p = os.environ.get('SM75_ENGINE_KEY_FILE')
    if p:
        try:
            with open(p, encoding='utf-8') as fh:
                k = fh.read().strip()
            if k:
                return k
        except OSError:
            pass
    return os.environ.get('SM75_ENGINE_KEY', '').strip()


def _parse_port(env_name: str, default: int) -> int:
    raw = os.environ.get(env_name, '').strip()
    if not raw:
        return default
    port = int(raw)
    if not (1 <= port <= 65535):
        raise ValueError(f'{env_name} must be in 1..65535, got {port}')
    return port


def _resolve_root(argv: list[str]) -> pathlib.Path:
    args = argv[1:]
    if len(args) >= 2:
        if args[0] != 'speedtest':
            raise SystemExit(f'Unsupported mode: {args[0]!r} (only speedtest is supported)')
        return pathlib.Path(args[1])
    if len(args) == 1 and args[0] != 'speedtest':
        return pathlib.Path(args[0])
    env_dir = os.environ.get('SM75_SPEEDTEST_APP_DIR', '').strip()
    if env_dir:
        return pathlib.Path(env_dir)
    raise SystemExit('Usage: original-test-server.py [speedtest] <app_dir>')


def _normalize_host(raw: str) -> str:
    h = (raw or '').strip().lower()
    if h.startswith('[') and h.endswith(']'):
        h = h[1:-1]
    if '%' in h:
        h = h.split('%', 1)[0]
    return h


def _parse_proc_fib_trie_ipv4s(text: str) -> list[str]:
    ips: list[str] = []
    prev_ip = ''
    for line in text.splitlines():
        s = line.strip()
        if '/32 host LOCAL' in s:
            if prev_ip and prev_ip not in ips:
                ips.append(prev_ip)
            prev_ip = ''
            continue
        parts = s.split()
        if parts:
            cand = parts[-1]
            try:
                ipaddress.IPv4Address(cand)
                prev_ip = cand
                continue
            except ValueError:
                pass
        if not s.startswith('/'):
            prev_ip = ''
    return ips


def _parse_proc_if_inet6(text: str) -> list[str]:
    ips: list[str] = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        hex_addr = parts[0]
        if len(hex_addr) != 32:
            continue
        try:
            addr = ipaddress.IPv6Address(bytes.fromhex(hex_addr))
            if not addr.is_unspecified and not addr.is_multicast:
                s = str(addr)
                if s not in ips:
                    ips.append(s)
        except ValueError:
            continue
    return ips


def _discover_local_interface_ips() -> set[str]:
    discovered: set[str] = set()

    # 1. Linux procfs (zero subprocess overhead, works in minimal containers)
    try:
        fib = pathlib.Path('/proc/net/fib_trie').read_text(encoding='utf-8', errors='ignore')
        discovered.update(_parse_proc_fib_trie_ipv4s(fib))
    except OSError:
        pass
    try:
        inet6 = pathlib.Path('/proc/net/if_inet6').read_text(encoding='utf-8', errors='ignore')
        discovered.update(_parse_proc_if_inet6(inet6))
    except OSError:
        pass

    # 2. POSIX SIOCGIFADDR ioctl across network interfaces (Linux)
    try:
        import fcntl  # type: ignore

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            for _idx, ifname in socket.if_nameindex():
                try:
                    req = struct.pack('256s', ifname.encode('utf-8')[:15])
                    res = fcntl.ioctl(sock.fileno(), 0x8915, req)
                    ip = socket.inet_ntoa(res[20:24])
                    if ip:
                        discovered.add(ip)
                except OSError:
                    continue
        finally:
            sock.close()
    except (ImportError, AttributeError, OSError):
        pass

    # 3. Default outbound interface IP probe
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(('8.8.8.8', 80))
            local_ip = sock.getsockname()[0]
            if local_ip:
                discovered.add(local_ip)
        finally:
            sock.close()
    except OSError:
        pass

    # 4. Fallback via `ip -o addr show` if still sparse
    if not discovered:
        try:
            out = subprocess.check_output(
                ['ip', '-o', 'addr', 'show'],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            for line in out.splitlines():
                tokens = line.split()
                for i, tok in enumerate(tokens):
                    if tok in ('inet', 'inet6') and i + 1 < len(tokens):
                        addr_str = tokens[i + 1].split('/', 1)[0]
                        try:
                            discovered.add(str(ipaddress.ip_address(addr_str)))
                        except ValueError:
                            pass
        except (OSError, subprocess.SubprocessError):
            pass

    return {_normalize_host(ip) for ip in discovered if ip}


def _allowed_engine_hosts() -> frozenset[str]:
    hosts: set[str] = {'127.0.0.1', 'localhost', '::1'}
    for env_key in ('SM75_LOCAL_ENGINE_HOSTS', 'SM75_CONSOLE_PUBLIC_HOST', 'SM75_CONTAINER_IP'):
        raw = os.environ.get(env_key, '').strip()
        if not raw:
            continue
        for part in raw.split(','):
            norm = _normalize_host(part)
            if norm:
                hosts.add(norm)
    hosts.update(_discover_local_interface_ips())
    return frozenset(hosts)


def _is_placeholder_or_empty_auth(request) -> bool:
    auth_raw = (request.headers.get('authorization') or '').strip()
    x_api_raw = (request.headers.get('x-api-key') or '').strip()

    if not auth_raw and not x_api_raw:
        return True

    def _is_managed_token(val: str) -> bool:
        low = val.strip().lower()
        if low == 'sm75-managed':
            return True
        if low.startswith('bearer'):
            rest = low[6:].strip()
            if rest == 'sm75-managed':
                return True
        return False

    if auth_raw and _is_managed_token(auth_raw):
        return True
    if x_api_raw and _is_managed_token(x_api_raw):
        return True
    return False


def _should_inject_engine_key(
    request,
    engine_port: int,
    allowed_hosts: frozenset[str] | tuple[str, ...],
) -> bool:
    if request.url.scheme not in ('http', 'https'):
        return False
    req_port = request.url.port
    if req_port is None:
        req_port = 443 if request.url.scheme == 'https' else 80
    if req_port != engine_port:
        return False
    # Strict SSRF isolation: NEVER inject local engine key for any external / non-local host!
    req_host = _normalize_host(request.url.host or '')
    if not req_host or req_host not in allowed_hosts:
        return False
    return _is_placeholder_or_empty_auth(request)


def _load_module(root: pathlib.Path, name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, str(root / filename))
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Unable to load {root / filename}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    root = _resolve_root(sys.argv).resolve()
    speedtest_port = _parse_port('SM75_SPEEDTEST_PORT', 18001)
    engine_port = _parse_port('SM75_ENGINE_PORT', 8000)
    allowed_hosts = _allowed_engine_hosts()

    deps_dir = root / 'deps'
    if deps_dir.is_dir():
        sys.path.insert(0, str(deps_dir))
    sys.path.insert(0, str(root))
    os.chdir(root)

    import httpx
    import uvicorn

    original_send = httpx.AsyncClient.send

    async def send(self, request, *args, **kwargs):
        if _should_inject_engine_key(request, engine_port, allowed_hosts):
            request.url = request.url.copy_with(scheme='http', host='127.0.0.1', port=engine_port)
            request.headers['host'] = f'127.0.0.1:{engine_port}'
            key = _engine_key()
            if key:
                request.headers['authorization'] = 'Bearer ' + key
                if 'x-api-key' in request.headers:
                    request.headers['x-api-key'] = key
            else:
                request.headers.pop('authorization', None)
                request.headers.pop('x-api-key', None)
        return await original_send(self, request, *args, **kwargs)

    httpx.AsyncClient.send = send

    m = _load_module(root, 'speed_original', 'llm_test_backend.py')
    m.current_port = speedtest_port
    uvicorn.run(m.app, host='127.0.0.1', port=speedtest_port, log_level='warning')


if __name__ == '__main__':
    main()
