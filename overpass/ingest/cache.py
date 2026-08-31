"""TTL disk cache and cross-process rate limiting for catalogue fetches.

CelesTrak and Space-Track are free services run on someone else's budget. The
design goal here is that being considerate is *structural*, not a matter of
remembering to be careful: the only HTTP path in this package goes through
:class:`CachedHttpClient`, which will not issue a request until the rate
limiter permits it and will not issue one at all if a fresh cache entry exists.

The rate limiter's last-request timestamp lives on disk, so restarting the
process -- the usual way an accidental hammering happens during development --
does not reset the clock.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

DEFAULT_CACHE_DIR = Path(
    os.environ.get("OVERPASS_CACHE_DIR")
    or Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "overpass"
)

#: Refusing to cache for less than this makes a polling loop physically
#: impossible to write by accident.
MIN_TTL_SECONDS = 300.0


class RateLimitExceeded(RuntimeError):
    """A request was refused because the caller would not wait for its slot."""


def _key_digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class CacheEntry:
    key: str
    body: bytes
    stored_at: float
    ttl: float
    meta: dict
    #: Wall time at which this entry was read (or written), taken from the
    #: owning cache's clock rather than ``time.time()`` so an injected clock
    #: governs age too.
    observed_at: float = 0.0

    @property
    def age(self) -> float:
        return max(0.0, self.observed_at - self.stored_at)

    @property
    def expired(self) -> bool:
        return self.age > self.ttl


class DiskCache:
    """A dead-simple keyed blob cache with per-entry TTL."""

    def __init__(self, root: Path | str = DEFAULT_CACHE_DIR,
                 default_ttl: float = 6 * 3600.0,
                 clock: Callable[[], float] = time.time):
        self.root = Path(root)
        if default_ttl < MIN_TTL_SECONDS:
            raise ValueError(
                f"default_ttl {default_ttl}s is below the {MIN_TTL_SECONDS}s floor; "
                "element sets are not updated that often and the upstream services "
                "are free")
        self.default_ttl = default_ttl
        self._clock = clock
        self.root.mkdir(parents=True, exist_ok=True)

    def _paths(self, key: str) -> tuple[Path, Path]:
        digest = _key_digest(key)
        return self.root / f"{digest}.body", self.root / f"{digest}.meta.json"

    def get(self, key: str, *, allow_stale: bool = False) -> CacheEntry | None:
        body_path, meta_path = self._paths(key)
        if not (body_path.exists() and meta_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        entry = CacheEntry(key=key, body=body_path.read_bytes(),
                           stored_at=float(meta.get("stored_at", 0.0)),
                           ttl=float(meta.get("ttl", self.default_ttl)),
                           meta=meta.get("meta", {}),
                           observed_at=self._clock())
        if entry.expired and not allow_stale:
            return None
        return entry

    def put(self, key: str, body: bytes, *, ttl: float | None = None,
            meta: Mapping | None = None) -> CacheEntry:
        ttl = self.default_ttl if ttl is None else float(ttl)
        if ttl < MIN_TTL_SECONDS:
            raise ValueError(f"ttl {ttl}s is below the {MIN_TTL_SECONDS}s floor")
        stored_at = self._clock()
        body_path, meta_path = self._paths(key)
        _atomic_write(body_path, body)
        _atomic_write(meta_path, json.dumps(
            {"key": key, "stored_at": stored_at, "ttl": ttl,
             "meta": dict(meta or {})}, indent=1).encode("utf-8"))
        return CacheEntry(key, body, stored_at, ttl, dict(meta or {}),
                          observed_at=stored_at)

    def purge(self, *, older_than: float | None = None) -> int:
        """Delete expired entries (or everything older than ``older_than`` seconds)."""
        removed = 0
        now = self._clock()
        for meta_path in self.root.glob("*.meta.json"):
            try:
                meta = json.loads(meta_path.read_text("utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = {}
            age = now - float(meta.get("stored_at", 0.0))
            limit = older_than if older_than is not None else float(
                meta.get("ttl", self.default_ttl))
            if age > limit:
                meta_path.with_name(meta_path.name.replace(".meta.json", ".body")).unlink(
                    missing_ok=True)
                meta_path.unlink(missing_ok=True)
                removed += 1
        return removed


class RateLimiter:
    """Minimum-interval limiter whose state survives process restarts.

    ``min_interval`` is the floor between two requests to the same scope (a
    host, normally). ``burst`` allows a small number of back-to-back requests
    before the floor engages, which is what a human clicking twice looks like.
    """

    def __init__(self, min_interval: float, *, scope: str = "default",
                 state_dir: Path | str = DEFAULT_CACHE_DIR,
                 burst: int = 1,
                 clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep):
        if min_interval <= 0:
            raise ValueError("min_interval must be positive")
        self.min_interval = float(min_interval)
        self.burst = max(1, int(burst))
        self.scope = scope
        self.state_path = Path(state_dir) / f"ratelimit-{_key_digest(scope)}.json"
        self._clock = clock
        self._sleep = sleep
        self.state_path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> list[float]:
        try:
            stamps = json.loads(self.state_path.read_text("utf-8"))
            return [float(s) for s in stamps][-self.burst:]
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return []

    def _save(self, stamps: list[float]) -> None:
        _atomic_write(self.state_path,
                      json.dumps(stamps[-self.burst:]).encode("utf-8"))

    def delay_until_allowed(self) -> float:
        """Seconds the caller must wait before the next request is permitted."""
        stamps = self._load()
        if len(stamps) < self.burst:
            return 0.0
        return max(0.0, (stamps[0] + self.min_interval) - self._clock())

    def acquire(self, *, block: bool = True, timeout: float | None = None) -> None:
        """Consume a slot, sleeping if necessary.

        With ``block=False`` a request that would be too soon raises
        :class:`RateLimitExceeded` rather than quietly going through.
        """
        wait = self.delay_until_allowed()
        if wait > 0.0:
            if not block:
                raise RateLimitExceeded(
                    f"{self.scope}: next request permitted in {wait:.1f}s")
            if timeout is not None and wait > timeout:
                raise RateLimitExceeded(
                    f"{self.scope}: would need to wait {wait:.1f}s, "
                    f"over the {timeout:.1f}s timeout")
            self._sleep(wait)
        stamps = self._load()
        stamps.append(self._clock())
        self._save(stamps)
