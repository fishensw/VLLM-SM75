"""Small standard-library HTTP client for benchmark requests."""

import http.client
import json
import urllib.error
import urllib.request


class RequestException(Exception):
    pass


class Response:
    def __init__(self, stream):
        self.stream = stream
        self.status_code = stream.status

    @property
    def text(self):
        try:
            return self.stream.read().decode("utf-8", errors="replace")
        except (OSError, http.client.HTTPException) as exc:
            raise RequestException(str(exc)) from exc
        finally:
            self.stream.close()

    def json(self):
        return json.loads(self.text)

    def iter_lines(self, decode_unicode=False):
        try:
            for line in self.stream:
                yield line.decode("utf-8", errors="replace").rstrip("\r\n") if decode_unicode else line.rstrip(b"\r\n")
        except (OSError, http.client.HTTPException) as exc:
            raise RequestException(str(exc)) from exc
        finally:
            self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stream.close()


def request(url, timeout, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        return Response(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as exc:
        return Response(exc)
    except (OSError, http.client.HTTPException) as exc:
        raise RequestException(str(exc)) from exc


def get(url, timeout):
    return request(url, timeout)


def post(url, json, timeout, stream=False):
    return request(url, timeout, json)
