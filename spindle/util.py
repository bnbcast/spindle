"""Shared helpers: hashing, JSONL IO, text utilities."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

_WS = re.compile(r"[ \t\u00a0\u2007\u202f]+")
_HYPHEN_BREAK = re.compile(r"(?<=[A-Za-z])-\n(?=[a-z])")
_TOKEN = re.compile(r"[a-z0-9]+")


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_hash(value: str, seed: int = 0) -> int:
    """Deterministic 64-bit hash, stable across machines and runs."""
    digest = hashlib.blake2b(
        value.encode("utf-8"), digest_size=8, salt=str(seed).encode("ascii")
    ).digest()
    return int.from_bytes(digest, "big")


def read_jsonl(path: str | Path) -> Iterator[dict]:
    p = Path(path)
    if not p.exists():
        return
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            fh.write("\n")
            count += 1
    os.replace(tmp, p)
    return count


def append_jsonl(path: str | Path, row: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
        fh.write("\n")


class JsonlWriter:
    """Streaming JSONL writer with atomic replace on success."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fh = None
        self._tmp: Path | None = None
        self.count = 0

    def __enter__(self) -> "JsonlWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp = self.path.with_name(self.path.name + ".tmp")
        self._fh = self._tmp.open("w", encoding="utf-8", newline="\n")
        return self

    def write(self, row: dict) -> None:
        assert self._fh is not None
        self._fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
        self._fh.write("\n")
        self.count += 1

    def __exit__(self, exc_type, exc, tb) -> None:
        assert self._fh is not None and self._tmp is not None
        self._fh.close()
        if exc_type is None:
            os.replace(self._tmp, self.path)
        else:
            self._tmp.unlink(missing_ok=True)


def read_json(path: str | Path, default: Any = None) -> Any:
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def read_json_any(path: str | Path, default: Any = None) -> Any:
    """Read a JSON file, transparently handling gzip (.json.gz)."""
    p = Path(path)
    if not p.exists():
        return default
    if p.suffix == ".gz":
        import gzip

        with gzip.open(p, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(p.read_text(encoding="utf-8"))


def write_json_gz(path: str | Path, obj: Any) -> None:
    """Write JSON as gzip, atomically. ~5-10x smaller than plain JSON."""
    import gzip

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    with gzip.open(tmp, "wb") as fh:
        fh.write(payload)
    os.replace(tmp, p)


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


def collapse_ws(text: str) -> str:
    return _WS.sub(" ", text)


def dehyphenate(text: str) -> str:
    return _HYPHEN_BREAK.sub("", text)


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def word_tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def word_shingles(text: str, k: int = 5) -> set[str]:
    toks = word_tokens(text)
    if not toks:
        return set()
    if len(toks) < k:
        return {" ".join(toks)}
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def human_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def slugify(text: str, max_len: int = 80) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "untitled"
