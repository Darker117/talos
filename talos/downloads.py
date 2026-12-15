"""Resumable, multi-connection downloads from Hugging Face.

How a model download runs:

- Every file is cut into 32 MiB pieces. A pool of persistent connections (8 by default)
  takes pieces from one queue in file order, so a connection that finishes moves straight
  on to the next piece, also of the next file: no slow tail at the end of each file and no
  pause between files. At the very end, the biggest piece still in flight is split so idle
  connections help finish it.
- A connection far slower than the others is reopened (a CDN edge can be ten times slower
  than its neighbours), one that sends nothing for 20 s is reopened, and if nothing at all
  arrives for a minute Talos asks Hugging Face for fresh links and reconnects everything.
- Hugging Face's CDN links expire after an hour; they are renewed before they run out.
- `<file>.part` is a sparse file, so a 56 GB file is ready in milliseconds instead of being
  filled with zeros first. Progress is checkpointed to `<file>.part.json`, so a stopped or
  crashed download resumes where it left off.
- The SHA-256 is computed while the file downloads, so checking a finished file is quick.
"""

from __future__ import annotations

import base64
import errno
import hashlib
import http.client
import json
import os
import shutil
import socket
import ssl
import statistics
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from . import config, hub, net, paths

PIECE = 32 << 20            # work unit handed to a connection
MIN_SPLIT = 4 << 20         # endgame: only split an in-flight piece with at least twice this left
READ = 1 << 20              # bytes per socket read
READ_TIMEOUT = 20.0         # seconds without a byte before a connection is reopened
STALL = 60.0                # seconds without a byte on any connection: fresh links, fresh connections
LINK_MARGIN = 180.0         # renew a CDN link this long before it expires
SLOW_FACTOR = 0.25          # a connection under a quarter of the median speed ...
SLOW_AFTER = 15.0           # ... measured over this many seconds is reopened
MAX_FAILS = 8               # failures in a row before a connection gives up
DEFAULT_CONNECTIONS = 8     # measured on HF's CDN: 8 connections beat 4 and 16

MANAGER: "DownloadManager | None" = None   # the running manager (self-repair re-downloads through it)


def repo_dir(repo: str) -> Path:
    return config.models_dir() / repo.replace("/", "__")


# ------------------------------------------------------------------ byte ranges
def _merge(ranges: list[list[int]]) -> list[list[int]]:
    out: list[list[int]] = []
    for a, b in sorted([int(r[0]), int(r[1])] for r in ranges if r[1] > r[0]):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _covered(ranges: list[list[int]]) -> int:
    return sum(b - a for a, b in ranges)


def _gaps(have: list[list[int]], size: int) -> list[list[int]]:
    gaps, pos = [], 0
    for a, b in have:
        if a > pos:
            gaps.append([pos, min(a, size)])
        pos = max(pos, b)
    if pos < size:
        gaps.append([pos, size])
    return [g for g in gaps if g[1] > g[0]]


def _prefix(have: list[list[int]]) -> int:
    return have[0][1] if have and have[0][0] == 0 else 0


def _state_ranges(st: dict | None, size: int | None = None) -> list[list[int]]:
    """Downloaded byte ranges from a `.part.json`: v2 keeps `have`, v1 kept `segments` of [start, end, got]."""
    if not st or (size is not None and st.get("size") != size):
        return []
    try:
        if "have" in st:
            return _merge([list(r) for r in st["have"]])
        return _merge([[s[0], s[0] + s[2]] for s in st.get("segments", []) if s[2] > 0])
    except (TypeError, IndexError, ValueError):
        return []


def _read_state(dest: Path) -> dict | None:
    try:
        return json.loads(Path(str(dest) + ".part.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _make_sparse(fh) -> bool:
    """Mark a new file sparse, so writing far into it allocates only what is written.

    Without this, Windows fills the gap before every write with zeros: preparing a 56 GB file
    took minutes, and writes far into a file crawled at a few MB/s."""
    if os.name != "nt":
        return True  # POSIX file systems leave holes by themselves
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        fn = k32.DeviceIoControl
        fn.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
        fn.restype = wintypes.BOOL
        n = wintypes.DWORD()
        return bool(fn(msvcrt.get_osfhandle(fh.fileno()), 0x000900C4, None, 0, None, 0, ctypes.byref(n), None))
    except Exception:
        return False  # FAT/exFAT drives: pieces still arrive almost in order, so the gaps stay small


# ------------------------------------------------------------------ links and connections
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):  # noqa: D401
        return None


_resolver = urllib.request.build_opener(_NoRedirect())


def _is_hub(url: str) -> bool:
    host = urllib.parse.urlsplit(url).hostname or ""
    hub_host = urllib.parse.urlsplit(net.HF).hostname or ""
    return host == hub_host or host.endswith(".huggingface.co")


def _resolve(repo: str, path: str) -> tuple[str, float]:
    """Follow Hugging Face's redirects by hand to the file's (signed, expiring) CDN link."""
    url = hub.resolve_url(repo, path)
    for _ in range(8):
        req = urllib.request.Request(url, headers={**net.hf_headers(url), "Range": "bytes=0-0"})
        try:
            r = _resolver.open(req, timeout=30)
        except urllib.error.HTTPError as e:
            loc = e.headers.get("Location") if e.code in (301, 302, 303, 307, 308) else None
            if loc:
                e.close()
                url = urllib.parse.urljoin(url, loc)
                if _is_hub(url):
                    continue  # another hop on the Hub itself (renamed repos, cached small files)
                break  # sent to the CDN: that is the download link
            raise
        r.close()
        break  # served right here (small files stored on the Hub itself)
    else:
        raise IOError(f"too many redirects while looking up {path}")
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    try:
        exp = float(q["Expires"][0])
    except (KeyError, ValueError, IndexError):
        try:
            exp = time.time() + float(q["X-Amz-Expires"][0])
        except (KeyError, ValueError, IndexError):
            exp = time.time() + 1800
    return url, exp


_SSL: ssl.SSLContext | None = None


def _ssl_ctx() -> ssl.SSLContext:
    global _SSL
    if _SSL is None:
        _SSL = ssl.create_default_context()
    return _SSL


def _connect(u: urllib.parse.SplitResult, timeout: float) -> http.client.HTTPConnection:
    host = u.hostname or ""
    port = u.port or (443 if u.scheme == "https" else 80)
    proxy = None
    if u.scheme == "https":
        try:
            if not urllib.request.proxy_bypass(host):
                proxy = urllib.request.getproxies().get("https")
        except Exception:
            proxy = None
    if proxy:  # system or HTTPS_PROXY proxy: tunnel through it with CONNECT
        p = urllib.parse.urlsplit(proxy if "://" in proxy else "http://" + proxy)
        c = http.client.HTTPSConnection(p.hostname, p.port or 8080, timeout=timeout, context=_ssl_ctx())
        hdrs = {}
        if p.username:
            cred = f"{urllib.parse.unquote(p.username)}:{urllib.parse.unquote(p.password or '')}"
            hdrs["Proxy-Authorization"] = "Basic " + base64.b64encode(cred.encode()).decode()
        c.set_tunnel(host, port, headers=hdrs)
        return c
    if u.scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout, context=_ssl_ctx())
    return http.client.HTTPConnection(host, port, timeout=timeout)


class _Conn:
    """One kept-alive connection; reopened when the host changes or after an error."""

    def __init__(self):
        self.c: http.client.HTTPConnection | None = None
        self.key: tuple | None = None

    def request(self, url: str, headers: dict[str, str]) -> tuple[http.client.HTTPResponse, bool]:
        """Returns the response and whether a new connection had to be opened."""
        u = urllib.parse.urlsplit(url)
        key = (u.scheme, u.hostname, u.port)
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        fresh = self.c is None or self.key != key
        if fresh:
            self.close()
            self.c, self.key = _connect(u, READ_TIMEOUT), key
        try:
            self.c.request("GET", path, headers=headers)
            return self.c.getresponse(), fresh
        except (http.client.RemoteDisconnected, http.client.BadStatusLine, ConnectionError):
            if fresh:
                raise
            # the server had already closed this kept-alive connection: one fresh try
            self.close()
            self.c, self.key = _connect(u, READ_TIMEOUT), key
            self.c.request("GET", path, headers=headers)
            return self.c.getresponse(), True

    def close(self) -> None:
        c, self.c = self.c, None
        if c is not None:
            try:
                c.close()
            except Exception:
                pass

    def abort(self) -> None:
        """From another thread: make a blocked read on this connection return at once."""
        c = self.c
        try:
            if c is not None and c.sock is not None:
                c.sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass


class _LinkGone(Exception):
    """The CDN link expired or was refused: get a fresh one from Hugging Face."""


class _Recycle(Exception):
    """This connection was reopened on purpose (too slow, or the transfer stopped)."""


# ------------------------------------------------------------------ one transfer
class _File:
    def __init__(self, base: Path, meta: dict[str, Any]):
        self.path = meta["path"]
        self.size = int(meta["size"])
        self.sha = (meta.get("sha256") or "").lower() or None
        self.dest = base / meta["path"]
        self.part = Path(str(self.dest) + ".part")
        self.state_file = Path(str(self.dest) + ".part.json")
        self.have: list[list[int]] = []
        self.todo: deque[_Piece] = deque()
        self.inflight: set[_Piece] = set()
        self.fh = None
        self.wlock = threading.Lock()
        self.link: str | None = None
        self.link_exp = 0.0
        self.link_t = 0.0       # when the link was fetched
        self.link_lock = threading.Lock()
        self.opened = False     # part file open, pieces queued
        self.complete = False   # every byte written
        self.finished = False   # verified and renamed into place
        self.prior = 0          # bytes already on disk, for progress before the file is opened
        self.hash_pos = 0
        self.hash_hex: str | None = None
        self.hash_done = threading.Event()


class _Piece:
    __slots__ = ("f", "start", "pos", "end")

    def __init__(self, f: _File, start: int, end: int):
        self.f, self.start, self.pos, self.end = f, start, start, end


class _Lane:
    """One connection and the piece it is working on."""

    def __init__(self, idx: int):
        self.idx = idx
        self.conn = _Conn()
        self.piece: _Piece | None = None
        self.got = 0                    # bytes received by this lane
        self.hist: deque[tuple[float, int]] = deque()
        self.conn_t = 0.0               # when the current connection opened
        self.recycle = False
        self.recycled_t = 0.0
        self.fails = 0
        self.alive = True


def _rate(samples: deque, now: float, window: float) -> float:
    if not samples:
        return 0.0
    t0, r0 = samples[0]
    for t, r in samples:
        if now - t <= window:
            t0, r0 = t, r
            break
    return (samples[-1][1] - r0) / (now - t0) if now - t0 >= 1 else 0.0


class _Transfer:
    """Downloads every file of one job through a shared pool of connections."""

    def __init__(self, job: "Job", base: Path):
        self.j = job
        self.files = [_File(base, f) for f in job.files]
        for f in self.files:
            if f.dest.exists() and f.dest.stat().st_size == f.size:
                f.finished = True
            elif f.part.exists():
                f.prior = _covered(_state_ranges(_read_state(f.dest), f.size))
        self.cv = threading.Condition(threading.RLock())
        self.next = 0                   # next file to open
        self.lanes: list[_Lane] = []
        self.fatal: Exception | None = None
        self.errors: list[Exception] = []
        self.closing = False
        self.recv = 0                   # bytes received this run
        self.samples: deque[tuple[float, int]] = deque()
        self.last_recv = 0
        self.last_recv_t = time.time()
        self.last_kick = 0.0
        self.hashers: list[threading.Thread] = []
        self.finishers: list[threading.Thread] = []
        try:
            n = int(config.get("download_connections") or DEFAULT_CONNECTIONS)
        except (TypeError, ValueError):
            n = DEFAULT_CONNECTIONS
        self.n = max(1, min(16, n))

    # ---------------------------------------------------------- run
    def run(self) -> None:
        j = self.j
        if all(f.finished for f in self.files):
            return
        j.phase, j.conns, j.file_count = "connecting", 0, len(self.files)
        self.lanes = [_Lane(i) for i in range(self.n)]
        lanes = [threading.Thread(target=self._lane, args=(ln,), daemon=True, name=f"talos-dl-{ln.idx}")
                 for ln in self.lanes]
        for t in lanes:
            t.start()
        last_save = time.time()
        try:
            while not j.stop.wait(0.5):
                self._tick()
                if time.time() - last_save > 3:
                    self._save_all()
                    last_save = time.time()
                if self.fatal or all(f.finished for f in self.files):
                    break
                if not any(t.is_alive() for t in lanes) and not any(t.is_alive() for t in self.finishers):
                    break  # every connection gave up, or nothing is left to do (hashers wait for data: not counted)
        finally:
            with self.cv:
                self.closing = True
                self.cv.notify_all()
            for ln in self.lanes:
                ln.conn.abort()
            for t in lanes + self.finishers + self.hashers:
                t.join(timeout=15)
            self._save_all()
            for f in self.files:
                self._close(f)
            if j.state == "cancelled" and getattr(j, "delete_partial", True):
                for f in self.files:
                    for p in (f.part, f.state_file):
                        try:
                            p.unlink()
                        except OSError:
                            pass
            j.conns, j.speed, j.eta_speed = 0, 0.0, 0.0
        if j.stop.is_set():
            return
        if self.fatal:
            raise self.fatal
        if not all(f.finished for f in self.files):
            raise self.errors[0] if self.errors else IOError("the download stopped before it finished")

    # ---------------------------------------------------------- work queue
    def _take(self, lane: _Lane) -> _Piece | None:
        waited = False
        with self.cv:
            while not (self.j.stop.is_set() or self.fatal or self.closing):
                if waited:
                    lane.hist.clear()  # an idle spell is not a slow connection
                for f in self.files:
                    if f.opened and f.todo:
                        p = f.todo.popleft()
                        f.inflight.add(p)
                        lane.piece = p
                        return p
                if self.next < len(self.files):
                    f = self.files[self.next]
                    self.next += 1
                    if not f.finished:
                        try:
                            self._open(f)
                        except OSError as e:
                            self.fatal = e
                            self.cv.notify_all()
                            return None
                    continue
                # endgame: help with the biggest piece still in flight
                best = max((p for f in self.files for p in f.inflight), key=lambda p: p.end - p.pos, default=None)
                if best is None:
                    return None  # nothing queued and nothing in flight: all done
                if best.end - best.pos >= 2 * MIN_SPLIT:
                    mid = best.pos + (best.end - best.pos) // 2
                    q = _Piece(best.f, mid, best.end)
                    best.end = mid
                    best.f.inflight.add(q)
                    lane.piece = q
                    return q
                self.cv.wait(1)
                waited = True
            return None

    def _open(self, f: _File) -> None:
        """Called with the lock held: open the part file and queue the pieces still missing."""
        f.dest.parent.mkdir(parents=True, exist_ok=True)
        have = _state_ranges(_read_state(f.dest), f.size) if f.part.exists() else []
        if have:
            psize = f.part.stat().st_size
            have = [[a, min(b, psize)] for a, b in have if a < psize]  # never trust bytes past the end
            f.fh = open(f.part, "r+b", buffering=0)
        else:
            f.fh = open(f.part, "wb", buffering=0)
            _make_sparse(f.fh)
        f.have = have
        for a, b in _gaps(have, f.size):
            for s in range(a, b, PIECE):
                f.todo.append(_Piece(f, s, min(b, s + PIECE)))
        f.opened = True
        self._save_file(f)
        if f.sha:
            self._spawn(self._hash, f, "hash")
        if not f.todo:
            f.complete = True
            self._spawn(self._finish, f, "finish")

    def _spawn(self, fn, f: _File, what: str) -> None:
        t = threading.Thread(target=fn, args=(f,), daemon=True, name=f"talos-dl-{what}")
        (self.hashers if what == "hash" else self.finishers).append(t)
        t.start()

    def _give_back(self, lane: _Lane, p: _Piece) -> None:
        with self.cv:
            f = p.f
            f.inflight.discard(p)
            if p.pos > p.start:
                f.have = _merge(f.have + [[p.start, p.pos]])
            if p.pos < p.end:
                f.todo.appendleft(_Piece(f, p.pos, p.end))
            lane.piece = None
            self.cv.notify_all()

    def _piece_done(self, lane: _Lane, p: _Piece) -> None:
        with self.cv:
            f = p.f
            f.inflight.discard(p)
            f.have = _merge(f.have + [[p.start, p.pos]])
            lane.piece = None
            if not f.todo and not f.inflight and not f.complete and _covered(f.have) >= f.size:
                f.complete = True
                self._spawn(self._finish, f, "finish")
            self.cv.notify_all()

    # ---------------------------------------------------------- a connection
    def _lane(self, lane: _Lane) -> None:
        j = self.j
        try:
            while not (j.stop.is_set() or self.fatal or self.closing):
                p = self._take(lane)
                if p is None:
                    break
                if lane.recycle:  # asked to start over on a fresh connection
                    lane.conn.close()
                    lane.recycle = False
                try:
                    self._pull(lane, p)
                except Exception as e:
                    lane.conn.close()
                    self._give_back(lane, p)
                    if j.stop.is_set() or self.closing:
                        break
                    if lane.recycle or isinstance(e, _Recycle):
                        lane.recycle = False
                        continue
                    if self._is_fatal(e):
                        with self.cv:
                            self.fatal = self.fatal or e
                            self.cv.notify_all()
                        break
                    if isinstance(e, _LinkGone):
                        with p.f.link_lock:
                            stale = time.time() - p.f.link_t > 30 or time.time() > p.f.link_exp - LINK_MARGIN
                            p.f.link = None
                        if stale:
                            continue  # an old link ran out: fetch a fresh one at once, no penalty
                    lane.fails += 1
                    if lane.fails >= MAX_FAILS:
                        self.errors.append(e)
                        break
                    j.stop.wait(min(30, 2 ** lane.fails))
                    continue
                lane.fails = 0
                self._piece_done(lane, p)
        finally:
            lane.alive = False
            lane.piece = None
            lane.conn.close()
            with self.cv:
                self.cv.notify_all()

    @staticmethod
    def _is_fatal(e: Exception) -> bool:
        if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404):
            return True  # login, gated repo or a wrong name: retrying will not help
        return isinstance(e, OSError) and getattr(e, "errno", None) == errno.ENOSPC

    def _link(self, f: _File) -> str:
        with f.link_lock:
            if self.fatal:
                raise _Recycle("stopping")  # don't ask the Hub again for a file it just refused
            if not f.link or time.time() > f.link_exp - LINK_MARGIN:
                f.link, f.link_exp = _resolve(self.j.repo, f.path)
                f.link_t = time.time()
            return f.link

    def _pull(self, lane: _Lane, p: _Piece) -> None:
        f = p.f
        url = self._link(f)
        with self.cv:
            start, end = p.pos, p.end
        hdrs = net.hf_headers(url)  # adds the HF token only for the Hub itself, never for the CDN
        hdrs["Range"] = f"bytes={start}-{end - 1}"
        hdrs["Accept-Encoding"] = "identity"
        r, fresh = lane.conn.request(url, hdrs)
        if fresh:
            lane.conn_t = time.time()
            lane.hist.clear()
        if r.status in (301, 302, 303, 307, 308) and r.getheader("Location"):
            r.read()
            with f.link_lock:
                f.link = urllib.parse.urljoin(url, r.getheader("Location"))
            raise _Recycle("moved")
        if r.status in (401, 403, 404, 410) and not _is_hub(url):
            raise _LinkGone(f"the download link answered {r.status}")
        if r.status not in (200, 206):
            raise urllib.error.HTTPError(url, r.status, r.reason, r.headers, None)
        if r.status == 200 and not (start == 0 and end == f.size):
            raise IOError("the server ignored the byte range")
        if r.status == 206 and not (r.getheader("Content-Range") or "").startswith(f"bytes {start}-"):
            raise IOError(f"unexpected Content-Range {r.getheader('Content-Range')!r}")
        while True:
            with self.cv:
                want = min(READ, p.end - p.pos)
            if want <= 0:
                break
            buf = r.read(want)
            if not buf:
                raise IOError("the connection closed early")
            self._write(f, p.pos, buf)
            with self.cv:
                p.pos += len(buf)
                self.recv += len(buf)
                lane.got += len(buf)
            if lane.recycle:
                raise _Recycle("too slow")
            if self.j.stop.is_set() or self.closing:
                raise _Recycle("stopped")
        if not r.isclosed():
            lane.conn.close()  # the piece was split: the rest of this answer is someone else's

    @staticmethod
    def _write(f: _File, off: int, buf: bytes) -> None:
        with f.wlock:
            f.fh.seek(off)
            mv = memoryview(buf)
            while mv:
                n = f.fh.write(mv)
                mv = mv[n:]

    # ---------------------------------------------------------- checksum and finishing
    def _covered_now(self, f: _File) -> list[list[int]]:
        with self.cv:
            return _merge(f.have + [[p.start, p.pos] for p in f.inflight if p.pos > p.start])

    def _hash(self, f: _File) -> None:
        """SHA-256 of the part file, following the downloaded prefix as it grows."""
        h = hashlib.sha256()
        try:
            with open(f.part, "rb", buffering=0) as rd:
                while f.hash_pos < f.size:
                    if self.j.stop.is_set() or self.closing:
                        return
                    limit = _prefix(self._covered_now(f))
                    if limit <= f.hash_pos:
                        self.j.stop.wait(0.3)
                        continue
                    rd.seek(f.hash_pos)
                    b = rd.read(min(8 << 20, limit - f.hash_pos))
                    if not b:
                        self.j.stop.wait(0.3)
                        continue
                    h.update(b)
                    f.hash_pos += len(b)
            f.hash_hex = h.hexdigest()
        except OSError:
            pass
        finally:
            f.hash_done.set()

    def _finish(self, f: _File) -> None:
        try:
            if f.sha:
                while not f.hash_done.wait(0.5):
                    if self.j.stop.is_set() or self.closing:
                        return
                if f.hash_hex is None:
                    return  # stopped part-way; the next run checks again
                if f.hash_hex != f.sha:
                    self._close(f)
                    for p in (f.part, f.state_file):
                        try:
                            p.unlink()
                        except OSError:
                            pass
                    raise IOError(f"checksum mismatch for {f.path}; the damaged file was removed and downloads again")
            self._close(f)
            for attempt in range(40):  # an antivirus scan can hold a fresh file for a moment
                try:
                    os.replace(f.part, f.dest)
                    break
                except PermissionError:
                    if attempt == 39:
                        raise
                    time.sleep(0.5)
            try:
                f.state_file.unlink()
            except OSError:
                pass
            f.finished = True
        except Exception as e:
            with self.cv:
                self.fatal = self.fatal or e
                self.cv.notify_all()

    @staticmethod
    def _close(f: _File) -> None:
        with f.wlock:
            if f.fh is not None:
                try:
                    f.fh.close()
                except OSError:
                    pass
                f.fh = None

    # ---------------------------------------------------------- bookkeeping
    def _save_file(self, f: _File) -> None:
        with self.cv:
            if not f.opened or f.finished or f.fh is None:
                return
            have = _merge(f.have + [[p.start, p.pos] for p in f.inflight if p.pos > p.start])
        tmp = f.state_file.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps({"v": 2, "size": f.size, "have": have}), encoding="utf-8")
            tmp.replace(f.state_file)
        except OSError:
            pass

    def _save_all(self) -> None:
        for f in self.files:
            self._save_file(f)

    def _tick(self) -> None:
        j, now = self.j, time.time()
        with self.cv:
            done, cur, cur_i = 0, None, 0
            for i, f in enumerate(self.files):
                if f.finished:
                    done += f.size
                    continue
                if f.opened:
                    done += _covered(_merge(f.have + [[p.start, p.pos] for p in f.inflight if p.pos > p.start]))
                    if cur is None and not f.complete:
                        cur, cur_i = f, i
                else:
                    done += f.prior
            recv = self.recv
            active = [ln for ln in self.lanes if ln.alive and ln.piece is not None]
            checking = [f for f in self.files if f.complete and not f.finished]
        j.done_bytes = min(done, j.total)
        self.samples.append((now, recv))
        while len(self.samples) > 2 and now - self.samples[0][0] > 30:
            self.samples.popleft()
        j.speed = _rate(self.samples, now, 8)
        j.eta_speed = _rate(self.samples, now, 30)
        if recv > self.last_recv:
            self.last_recv, self.last_recv_t = recv, now
        j.conns = len(active)
        if cur is not None:
            j.current, j.file_index = cur.path, cur_i + 1
        j.verify = None
        if checking and not active:
            j.phase = "verifying"
            f = checking[0]
            j.current = f.path
            j.verify = (f.hash_pos / f.size) if (f.sha and f.size) else 1.0
        elif not active:
            j.phase = "finishing" if all(f.finished or f.complete for f in self.files) else "connecting"
        elif now - self.last_recv_t > 10:
            j.phase = "waiting for Hugging Face"
        else:
            j.phase = "downloading"
        # nothing at all for a minute: fresh links and fresh connections for everyone
        if active and now - self.last_recv_t > STALL and now - self.last_kick > STALL:
            self.last_kick = now
            for f in self.files:
                with f.link_lock:
                    f.link = None
            for ln in self.lanes:
                ln.recycle = True
                ln.conn.abort()
            j.phase = "reconnecting"
        self._check_slow(now, active)

    def _check_slow(self, now: float, active: list[_Lane]) -> None:
        rates = {}
        for ln in active:
            ln.hist.append((now, ln.got))
            while len(ln.hist) > 2 and now - ln.hist[0][0] > SLOW_AFTER:
                ln.hist.popleft()
            if ln.conn_t and now - ln.conn_t >= SLOW_AFTER and now - ln.hist[0][0] >= SLOW_AFTER * 0.8:
                rates[ln] = (ln.hist[-1][1] - ln.hist[0][1]) / (now - ln.hist[0][0])
        if len(rates) < 3:
            return
        median = statistics.median(rates.values())
        if median < 512 * 1024:
            return  # everything is slow: the line, not one connection
        for ln, r in rates.items():
            if r < SLOW_FACTOR * median and now - ln.recycled_t > 30:
                ln.recycle, ln.recycled_t = True, now
                ln.conn.abort()


# ------------------------------------------------------------------ jobs and the queue
class Job:
    def __init__(self, repo: str, label: str, files: list[dict[str, Any]], jid: str | None = None):
        self.id = jid or uuid.uuid4().hex[:10]
        self.repo, self.label, self.files = repo, label, files
        self.state = "queued"       # queued | downloading | done | paused | error | cancelled
        self.error: str | None = None
        self.created = time.time()
        self.done_bytes = 0
        self.speed = 0.0            # bytes/s over the last 8 s
        self.eta_speed = 0.0        # bytes/s over the last 30 s, for a steadier time left
        self.phase = ""             # connecting | downloading | waiting for Hugging Face | reconnecting | verifying
        self.conns = 0              # connections receiving right now
        self.file_index = 0
        self.file_count = len(files)
        self.verify: float | None = None
        self.current = ""
        self.stop = threading.Event()
        self.delete_partial = True
        self.then_load = False      # load the model as soon as the download finishes
        self.retries = 0            # automatic retries after a failed attempt
        self.not_before = 0.0       # earliest time of the next automatic retry

    @property
    def total(self) -> int:
        return sum(int(f["size"]) for f in self.files)

    def to_dict(self) -> dict[str, Any]:
        rem = max(0, self.total - self.done_bytes)
        pace = self.eta_speed if self.eta_speed > 1 else self.speed
        running = self.state == "downloading"
        return {"id": self.id, "repo": self.repo, "label": self.label, "state": self.state,
                "error": self.error, "total": self.total, "done": self.done_bytes,
                "speed": round(self.speed) if running else 0,
                "eta": int(rem / pace) if running and pace > 1 else None,
                "phase": self.phase if running else "", "connections": self.conns if running else 0,
                "file_index": self.file_index, "file_count": self.file_count,
                "verify": self.verify if running else None,
                "current": self.current, "files": len(self.files), "created": self.created,
                "then_load": self.then_load, "retries": self.retries}

    def persist(self) -> dict[str, Any]:
        return {"id": self.id, "repo": self.repo, "label": self.label, "files": self.files,
                "state": self.state, "created": self.created, "then_load": self.then_load}


def pick_mmproj(files: list[dict[str, Any]]) -> dict[str, Any]:
    """One vision projector per model: prefer F16/BF16 (projectors are small and lose accuracy fast when
    quantised), then Q8_0, then whatever is smallest; prefer the repo root."""
    def rank(f: dict[str, Any]) -> tuple:
        low = f["path"].lower()
        q = 0 if ("f16" in low or "bf16" in low) else 1 if "q8" in low else 2 if "f32" not in low else 3
        return ("/" in f["path"], q, f["size"])
    return sorted(files, key=rank)[0]


class DownloadManager:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.on_done: list = []     # callbacks(job) when a download completes
        global MANAGER
        MANAGER = self
        self._load()
        threading.Thread(target=self._worker, daemon=True, name="talos-downloads").start()

    # ------------------------------------------------------------ persistence
    def _db(self) -> Path:
        return paths.app_dir() / "downloads.json"

    def _load(self) -> None:
        try:
            for d in json.loads(self._db().read_text(encoding="utf-8")):
                j = Job(d["repo"], d["label"], d["files"], d["id"])
                j.created = d.get("created", time.time())
                j.state = d.get("state", "paused")
                j.then_load = bool(d.get("then_load"))
                if j.state in ("queued", "downloading", "verifying"):
                    # downloads that were running when Talos closed carry on by themselves
                    j.state = "queued" if config.get("resume_downloads") else "paused"
                j.done_bytes = self._bytes_on_disk(j)
                self.jobs[j.id] = j
        except (OSError, ValueError, KeyError):
            pass

    def _save(self) -> None:
        with self.lock:
            data = [j.persist() for j in self.jobs.values() if j.state != "cancelled"]
        tmp = self._db().with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(self._db())

    def _bytes_on_disk(self, j: Job) -> int:
        base = repo_dir(j.repo)
        n = 0
        for f in j.files:
            p = base / f["path"]
            if p.exists():
                n += int(f["size"])
            elif Path(str(p) + ".part").exists():
                n += _covered(_state_ranges(_read_state(p), int(f["size"])))
        return n

    # ------------------------------------------------------------ api
    def add(self, repo: str, label: str, files: list[dict[str, Any]], then_load: bool = False) -> Job:
        with self.lock:
            for j in self.jobs.values():
                if j.repo == repo and j.label == label and j.state not in ("done", "cancelled", "error"):
                    if j.state == "paused":
                        j.state = "queued"
                        self.wake.set()
                    j.then_load = j.then_load or then_load
                    return j
            j = Job(repo, label, files)
            j.then_load = then_load
            self.jobs[j.id] = j
        self._save()
        self.wake.set()
        return j

    def add_variant(self, repo: str, variant_key: str, with_drafter: bool = True, then_load: bool = False) -> Job:
        tree = hub.repo_tree(repo)
        g = hub.group_variants(tree)
        v = next((x for x in g["variants"] if x["key"] == variant_key or x["label"] == variant_key), None)
        if not v:
            raise ValueError(f"no variant {variant_key!r} in {repo}")
        files = list(v["files"])
        if with_drafter and g["drafters"]:
            # Prefer the Q8_0 drafter at the repo root (what llama.cpp finds automatically).
            d = sorted(g["drafters"], key=lambda f: ("/" in f["path"], "q8" not in f["path"].lower()))[0]
            files.append(d)
        if g["mmproj"] and config.get("vision"):
            files.append(pick_mmproj(g["mmproj"]))
        need = sum(f["size"] for f in files)
        free = shutil.disk_usage(config.models_dir()).free
        if need > free + self._bytes_on_disk(Job(repo, v["label"], files)):
            raise ValueError(f"needs {need / 1e9:.1f} GB but only {free / 1e9:.1f} GB is free on the models drive")
        return self.add(repo, v["label"], files, then_load=then_load)

    def repair_model(self, model: dict[str, Any], then_load: bool = False) -> str | None:
        """Compare an installed model's files with the Hub and download again the ones that differ.

        Returns what was done, or None when nothing looks wrong (or the model is not from the Hub)."""
        repo = model.get("repo")
        if not repo:
            return None
        base = repo_dir(repo)
        tree = {f["path"]: f for f in hub.repo_tree(repo)}
        first = Path(model["path"])
        try:
            rel_first = first.relative_to(base).as_posix()
        except ValueError:
            return None
        stem = rel_first.split("-00001-of-")[0].removesuffix(".gguf")
        mine = [f for p, f in tree.items() if p.startswith(stem) and p.endswith(".gguf")]
        bad = []
        for f in mine:
            local = base / f["path"]
            if not local.exists() or local.stat().st_size != int(f["size"]):
                bad.append(f)
        if not bad:
            return None
        for f in bad:
            try:
                (base / f["path"]).unlink()
            except OSError:
                pass
        label = model.get("quant") or hub.quant_label(rel_first)
        self.add(repo, label, mine, then_load=then_load)
        return (f"{len(bad)} damaged file{'s' if len(bad) > 1 else ''} of {model.get('name', repo)} "
                f"{'are' if len(bad) > 1 else 'is'} downloading again; it loads by itself when done")

    def list(self) -> list[dict[str, Any]]:
        with self.lock:
            return [j.to_dict() for j in sorted(self.jobs.values(), key=lambda j: -j.created)
                    if j.state != "cancelled"]

    def pause(self, jid: str) -> None:
        j = self.jobs.get(jid)
        if j and j.state in ("queued", "downloading"):
            j.stop.set()
            j.state = "paused"
            self._save()

    def resume(self, jid: str) -> None:
        j = self.jobs.get(jid)
        if j and j.state in ("paused", "error", "queued"):
            j.stop.clear()
            j.error = None
            j.state, j.not_before, j.retries = "queued", 0.0, 0
            self._save()
            self.wake.set()

    def cancel(self, jid: str, delete_partial: bool = True) -> None:
        j = self.jobs.get(jid)
        if not j:
            return
        j.delete_partial = delete_partial
        j.stop.set()
        prev = j.state
        j.state = "cancelled"
        if delete_partial and prev != "done":
            # a running transfer deletes its files itself once it has let go of them
            base = repo_dir(j.repo)
            for f in j.files:
                for suffix in (".part", ".part.json"):
                    p = base / (f["path"] + suffix)
                    try:
                        p.unlink()
                    except OSError:
                        pass
        with self.lock:
            self.jobs.pop(jid, None)
        self._save()

    # ------------------------------------------------------------ worker
    def _worker(self) -> None:
        while True:
            self.wake.wait(2)
            self.wake.clear()
            job = None
            with self.lock:
                for j in sorted(self.jobs.values(), key=lambda j: j.created):
                    if j.state == "queued" and j.not_before <= time.time():
                        job = j
                        break
            if job:
                self._run(job)

    def _run(self, j: Job) -> None:
        j.state, j.error = "downloading", None
        j.stop.clear()
        self._save()
        try:
            _Transfer(j, repo_dir(j.repo)).run()
            if not j.stop.is_set():
                j.state, j.current, j.speed, j.phase = "done", "", 0.0, ""
                j.done_bytes = j.total
                j.error = None
                j.retries = 0
        except Exception as e:
            if not j.stop.is_set():
                j.state, j.error = "error", net.http_error_text(e)
                self._retry_later(j, e)
        finally:
            if j.state == "downloading":
                j.state = "paused"
            self._save()
        if j.state == "done":
            for cb in list(self.on_done):
                try:
                    cb(j)
                except Exception:
                    pass

    def _retry_later(self, j: Job, e: Exception) -> None:
        """Self-repair for downloads: retry network trouble with growing pauses; explain what can't be retried."""
        if isinstance(e, OSError) and getattr(e, "errno", None) == errno.ENOSPC:
            free = shutil.disk_usage(config.models_dir()).free
            j.state = "paused"
            j.error = (f"the models drive is full ({free / 1e9:.1f} GB free). Free up space or pick another "
                       "models folder in Settings, then press Resume.")
            return
        if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404):
            return  # needs the user: login, licence or a wrong name. The message says what to do.
        if j.retries >= 6:
            j.error = f"{net.http_error_text(e)} (gave up after {j.retries} automatic retries; press Resume to try again)"
            return
        j.retries += 1
        wait = min(600, 15 * 2 ** (j.retries - 1))
        j.state, j.not_before = "queued", time.time() + wait
        j.error = f"{net.http_error_text(e)}: retrying by itself in {wait}s (try {j.retries} of 6)"
        threading.Timer(wait + 0.5, self.wake.set).start()
