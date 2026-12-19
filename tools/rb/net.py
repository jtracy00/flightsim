"""Network helpers for the build tools (the sim itself never touches the network).

Downloads go into the shared source cache, cache/sources/<source>/..., keyed by the source's own tile name, so
regions that overlap reuse them. Large files are fetched as parallel byte ranges (one connection to the NAIP
storage gives ~1.4 MB/s, eight give the line speed) and resume after an interruption.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import urllib3.util.connection

from .spec import ROOT_DIR
from .spec import fspaths as _fsp  # noqa: E402  (FS_CACHE / FS_REGIONS)

# Some public servers (geodata.epa.gov) publish an IPv6 address that never answers; requests has no
# happy-eyeballs fallback and waits out the timeout. IPv4 reaches every source the builder uses.
urllib3.util.connection.HAS_IPV6 = False

SOURCES = _fsp.CACHE / "sources"
UA = "flightsim-regionbuild/0.2 (public-data build tool)"
_local = threading.local()


def _count(r, *args, **kwargs):
    """Bytes and time per host for the stage timer (WORKPLAN 11.0)."""
    from urllib.parse import urlparse
    from . import timing
    t = time.time()
    try:
        n = len(r.content)                    # read here so the time covers the body, not just the headers
    except Exception:  # noqa: BLE001 - a broken stream is retried by the caller
        n = 0
    timing.count_http(urlparse(r.url).netloc, n, r.elapsed.total_seconds() + time.time() - t)
    return r


def session() -> requests.Session:
    s = getattr(_local, "s", None)
    if s is None:
        s = _local.s = requests.Session()
        s.headers["User-Agent"] = UA
        a = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        s.mount("https://", a)
        s.hooks["response"].append(_count)
    return s


def retry(fn, tries: int = 6, what: str = ""):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - network flakiness, retried
            if k == tries - 1:
                raise
            print(f"    retry {k + 1} {what}: {str(e)[:160]}", flush=True)
            time.sleep(min(60, 2 * 2 ** k))


def get_json(url: str, params: dict | None = None, timeout: float = 60, tries: int = 5):
    def f():
        r = session().get(url, params=params, timeout=timeout)
        r.raise_for_status()
        return r.json()
    return retry(f, tries, url.split("?")[0][-60:])


def post_json(url: str, body: dict, timeout: float = 60, tries: int = 5):
    def f():
        r = session().post(url, json=body, timeout=timeout)
        r.raise_for_status()
        return r.json()
    return retry(f, tries, url[-60:])


def size_of(url: str) -> int:
    def f():
        r = session().get(url, headers={"Range": "bytes=0-0"}, timeout=60, stream=True)
        r.raise_for_status()
        cr = r.headers.get("Content-Range", "")
        r.close()
        if "/" in cr:
            return int(cr.rsplit("/", 1)[1])
        return int(r.headers.get("Content-Length", 0))
    return retry(f, 5, url.split("?")[0][-60:])


def download(url: str, dest: Path, workers: int = 8, chunk: int = 16 << 20, size: int | None = None,
             label: str = "") -> Path:
    """url -> dest, resumable. Byte ranges land in dest.part; finished ranges are listed in dest.part.json."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part, log = dest.with_name(dest.name + ".part"), dest.with_name(dest.name + ".part.json")
    n = size if size is not None else size_of(url)
    if n <= chunk:
        def whole():
            r = session().get(url, timeout=600)
            r.raise_for_status()
            return r.content
        data = retry(whole, 6, label or dest.name)
        part.write_bytes(data)
        os.replace(part, dest)
        return dest
    done = set(json.loads(log.read_text())) if log.exists() and part.exists() else set()
    if not part.exists():
        with open(part, "wb") as f:
            f.truncate(n)
    ranges = [(a, min(n, a + chunk) - 1) for a in range(0, n, chunk) if a not in done]
    lock = threading.Lock()
    t0, got = time.time(), [0]

    def one(rg):
        a, b = rg

        def f():
            r = session().get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=300)
            r.raise_for_status()
            if len(r.content) != b - a + 1:
                raise IOError(f"short range {len(r.content)} != {b - a + 1}")
            return r.content
        data = retry(f, 8, f"{label or dest.name} @{a}")
        with lock:
            with open(part, "r+b") as fh:
                fh.seek(a)
                fh.write(data)
            done.add(a)
            got[0] += len(data)
            log.write_text(json.dumps(sorted(done)))
        return a

    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(one, ranges)):
            if k % 16 == 15:
                el = time.time() - t0
                print(f"    {label or dest.name}: {len(done) * chunk / n:.0%} ({got[0] / el / 1e6:.1f} MB/s)", flush=True)
    os.replace(part, dest)
    log.unlink(missing_ok=True)
    return dest


_pc_tokens: dict[str, tuple[float, str]] = {}


def pc_sign(href: str) -> str:
    """Planetary Computer blob URLs need a SAS token (free, anonymous, ~1 h); cached per storage container."""
    from urllib.parse import urlparse
    u = urlparse(href)
    account = u.netloc.split(".")[0]
    container = u.path.lstrip("/").split("/")[0]
    key = f"{account}/{container}"
    exp, tok = _pc_tokens.get(key, (0.0, ""))
    if time.time() > exp - 300:
        d = get_json(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{account}/{container}")
        from datetime import datetime
        exp = datetime.fromisoformat(d["msft:expiry"].replace("Z", "+00:00")).timestamp()
        tok = d["token"]
        _pc_tokens[key] = (exp, tok)
    return f"{href}?{tok}"
