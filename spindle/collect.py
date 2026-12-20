"""Manifest-driven collection into the content-addressed store.

Remote fetches respect robots.txt by default and are spaced by a polite delay.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

from . import config
from .manifest import load_manifest
from .store import Store, kind_for
from .util import append_jsonl, now_iso

USER_AGENT = os.environ.get("SPINDLE_USER_AGENT", "Spindle/0.1 (data pipeline)")
MAX_BYTES = 100 * 1024 * 1024

_robots_cache: dict[str, RobotFileParser | None] = {}


class CollectError(RuntimeError):
    pass


def _robots_allowed(url: str) -> bool:
    parsed = urlparse(url)
    root = f"{parsed.scheme}://{parsed.netloc}"
    if root not in _robots_cache:
        parser = RobotFileParser()
        parser.set_url(root + "/robots.txt")
        try:
            parser.read()
        except Exception:
            parser = None
        _robots_cache[root] = parser
    parser = _robots_cache[root]
    if parser is None:  # robots.txt unavailable: be permissive, like browsers
        return True
    return parser.can_fetch(USER_AGENT, url)


def fetch_url(
    url: str, *, timeout: int = 30, max_bytes: int = MAX_BYTES, attempts: int = 3
) -> tuple[bytes, str | None]:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
            with urlopen(request, timeout=timeout) as response:
                content_type = response.headers.get_content_type()
                data = response.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise CollectError(f"document exceeds {max_bytes} bytes: {url}")
            return data, content_type
        except CollectError:
            raise
        except Exception as exc:  # network flakes: back off and retry
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(2 * (attempt + 1))
    raise CollectError(f"fetch failed after {attempts} attempts: {url}: {last_error}")


def _local_path(origin: str) -> Path:
    if origin.startswith("file://"):
        path = unquote(urlparse(origin).path)
        if os.name == "nt" and re.match(r"^/[A-Za-z]:", path):
            path = path[1:]
        return Path(path)
    return Path(origin)


def _acquire_lock(data_dir: Path) -> tuple[int, Path]:
    """Prevent two collectors from interleaving ledger writes."""
    lock_path = data_dir / ".collect.lock"
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise CollectError(
            f"another collect is running (lock: {lock_path}); "
            "delete the lock file if the process died"
        ) from exc
    os.write(fd, str(os.getpid()).encode("ascii"))
    return fd, lock_path


def collect(
    manifest_path: str | Path,
    *,
    limit: int | None = None,
    offset: int = 0,
    timeout: int = 30,
    dry_run: bool = False,
    delay: float = 0.5,
    ignore_robots: bool = False,
    store: Store | None = None,
) -> dict:
    entries = load_manifest(manifest_path)
    if offset:
        entries = entries[offset:]
    if limit is not None:
        entries = entries[:limit]
    store = store or Store()
    lock_fd: int | None = None
    lock_path: Path | None = None
    if not dry_run:
        lock_fd, lock_path = _acquire_lock(store.data_dir)
    stats = {"collected": 0, "skipped": 0, "failed": 0}
    try:
        for entry in entries:
            origin = entry["origin"]
            try:
                is_remote = origin.startswith(("http://", "https://"))
                if is_remote:
                    if not ignore_robots and not _robots_allowed(origin):
                        raise CollectError(f"robots.txt disallows fetching {origin}")
                    if dry_run:
                        print(f"[dry-run] fetch {origin}")
                        stats["collected"] += 1
                        continue
                    data, ctype = fetch_url(origin, timeout=timeout)
                    kind = kind_for(entry["kind"], ctype=ctype, name=origin)
                else:
                    path = _local_path(origin)
                    if not path.is_file():
                        raise CollectError(f"not a file: {path}")
                    if dry_run:
                        print(f"[dry-run] read {path}")
                        stats["collected"] += 1
                        continue
                    data = path.read_bytes()
                    kind = kind_for(entry["kind"], name=str(path))

                sha, _, existed = store.put_bytes(
                    data,
                    kind,
                    origin=origin,
                    license=entry["license"],
                    source=entry["source"],
                    title=entry["title"] or Path(urlparse(origin).path).name or origin,
                    tags=entry["tags"],
                )
                if existed:
                    stats["skipped"] += 1
                    print(f"[skip] {sha[:12]} {origin}")
                else:
                    stats["collected"] += 1
                    print(f"[ok]   {sha[:12]} {origin}")
            except Exception as exc:  # quarantine and keep going
                stats["failed"] += 1
                append_jsonl(
                    config.QUARANTINE / "collect-errors.jsonl",
                    {"origin": origin, "error": str(exc), "at": now_iso()},
                )
                print(f"[fail] {origin}: {exc}")
            if not dry_run and origin.startswith(("http://", "https://")) and delay:
                time.sleep(delay)
    finally:
        if lock_fd is not None and lock_path is not None:
            os.close(lock_fd)
            lock_path.unlink(missing_ok=True)
    print(
        f"collect: {stats['collected']} new, {stats['skipped']} existing, "
        f"{stats['failed']} failed"
    )
    return stats
