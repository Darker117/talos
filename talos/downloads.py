"""Resumable, multi-connection downloads from Hugging Face.

Each file is fetched as several byte ranges in parallel into `<file>.part`;
progress is checkpointed to `<file>.part.json`, so a stopped or crashed
download resumes where it left off. Finished files are checked against the
Hub's SHA-256 when it publishes one.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from . import config, hub, net, paths

SEG_MIN = 64 * 1024 * 1024
MAX_SEGMENTS = 8
CHUNK = 1024 * 1024


MANAGER: "DownloadManager | None" = None   # the running manager (self-repair re-downloads through it)


def repo_dir(repo: str) -> Path:
    return config.models_dir() / repo.replace("/", "__")


class Job:
    def __init__(self, repo: str, label: str, files: list[dict[str, Any]], jid: str | None = None):
        self.id = jid or uuid.uuid4().hex[:10]
        self.repo, self.label, self.files = repo, label, files
        self.state = "queued"       # queued | downloading | verifying | done | paused | error | cancelled
        self.error: str | None = None
        self.created = time.time()
        self.done_bytes = 0
        self.speed = 0.0
        self.current = ""
        self.stop = threading.Event()
        self.then_load = False      # load the model as soon as the download finishes
        self.retries = 0            # automatic retries after a failed attempt
        self.not_before = 0.0       # earliest time of the next automatic retry

    @property
    def total(self) -> int:
        return sum(f["size"] for f in self.files)

    def to_dict(self) -> dict[str, Any]:
        rem = max(0, self.total - self.done_bytes)
        return {"id": self.id, "repo": self.repo, "label": self.label, "state": self.state,
                "error": self.error, "total": self.total, "done": self.done_bytes,
                "speed": round(self.speed), "eta": int(rem / self.speed) if self.speed > 1 else None,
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
                n += f["size"]
            else:
                st = self._read_state(p)
                if st:
                    n += sum(s[2] for s in st["segments"])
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
        j.stop.set()
        prev = j.state
        j.state = "cancelled"
        if delete_partial and prev != "done":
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
        base = repo_dir(j.repo)
        try:
            prior = 0
            for f in j.files:
                if j.stop.is_set():
                    return
                j.current = f["path"]
                self._fetch(j, base / f["path"], f, prior)
                prior += int(f["size"])
                j.done_bytes = prior
            if not j.stop.is_set():
                j.state, j.current, j.speed = "done", "", 0.0
                j.done_bytes = j.total
                j.error = None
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
        import errno
        import urllib.error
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

    @staticmethod
    def _read_state(dest: Path) -> dict | None:
        try:
            return json.loads(Path(str(dest) + ".part.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _fetch(self, j: Job, dest: Path, f: dict[str, Any], prior: int = 0) -> None:
        size = int(f["size"])
        if dest.exists() and dest.stat().st_size == size:
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = Path(str(dest) + ".part")
        state_file = Path(str(dest) + ".part.json")
        st = self._read_state(dest)
        if not st or st.get("size") != size or not part.exists():
            n = 1 if size < SEG_MIN else min(MAX_SEGMENTS, max(1, size // SEG_MIN))
            step = size // n
            segs = [[i * step, (size if i == n - 1 else (i + 1) * step), 0] for i in range(n)]
            st = {"size": size, "segments": segs}
            with open(part, "wb") as fh:
                fh.truncate(size)
        url = hub.resolve_url(j.repo, f["path"])
        lock = threading.Lock()
        errors: list[Exception] = []
        window = [time.time(), sum(s[2] for s in st["segments"])]

        def save_state() -> None:
            with lock:
                tmp = state_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(st), encoding="utf-8")
                tmp.replace(state_file)

        def seg_worker(seg: list[int]) -> None:
            tries = 0
            while seg[0] + seg[2] < seg[1] and not j.stop.is_set():
                start = seg[0] + seg[2]
                try:
                    with net.open_url(url, headers={"Range": f"bytes={start}-{seg[1] - 1}"}, timeout=60) as r, \
                            open(part, "r+b") as out:
                        if r.status == 200 and start > 0:
                            raise IOError("server ignored range request")
                        out.seek(start)
                        while not j.stop.is_set():
                            buf = r.read(CHUNK)
                            if not buf:
                                break
                            buf = buf[: seg[1] - (seg[0] + seg[2])]
                            out.write(buf)
                            with lock:
                                seg[2] += len(buf)
                            if seg[0] + seg[2] >= seg[1]:
                                break
                    tries = 0
                except Exception as e:  # retry transient network errors
                    tries += 1
                    if tries > 6:
                        errors.append(e)
                        return
                    time.sleep(min(30, 2 ** tries))

        threads = [threading.Thread(target=seg_worker, args=(s,), daemon=True) for s in st["segments"]]
        for t in threads:
            t.start()
        last_save = time.time()
        while any(t.is_alive() for t in threads):
            time.sleep(0.5)
            got = sum(s[2] for s in st["segments"])
            j.done_bytes = prior + got
            now = time.time()
            if now - window[0] >= 2:
                inst = (got - window[1]) / (now - window[0])
                j.speed = inst if j.speed == 0 else j.speed * 0.6 + inst * 0.4
                window[:] = [now, got]
            if now - last_save > 3:
                save_state()
                last_save = now
        save_state()
        if errors:
            raise errors[0]
        if j.stop.is_set():
            return
        if f.get("sha256"):
            j.state = "verifying"
            h = hashlib.sha256()
            with open(part, "rb") as fh:
                while True:
                    if j.stop.is_set():
                        return
                    b = fh.read(8 * CHUNK)
                    if not b:
                        break
                    h.update(b)
            if h.hexdigest() != f["sha256"]:
                for p in (part, state_file):
                    try:
                        p.unlink()
                    except OSError:
                        pass
                raise IOError(f"checksum mismatch for {f['path']}; the partial file was removed, retry to download again")
            j.state = "downloading"
        os.replace(part, dest)
        try:
            state_file.unlink()
        except OSError:
            pass
