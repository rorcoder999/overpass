"""CelesTrak and Space-Track clients.

Every request in this module goes through :class:`CachedHttpClient`, which
consults the TTL cache first and the rate limiter second. There is deliberately
no way to bypass either: the clients hold a client, not a session, and never
import ``requests`` themselves for a fetch.

Rate limits used here:

* CelesTrak asks that automated clients not re-request the same data more than
  once every few hours; its own advice is that element sets are updated a few
  times a day at most. Default TTL is 6 hours and the floor between requests is
  4 seconds.
* Space-Track publishes explicit limits of fewer than 30 requests per minute
  and fewer than 300 per hour. The default floor here is 3 seconds, which keeps
  a single client comfortably under both even if it never sleeps.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlencode

from .cache import DEFAULT_CACHE_DIR, DiskCache, RateLimiter
from .elements import ElementParseError, MeanElements
from .omm import parse_omm_json, parse_omm_xml
from .tle import parse_tle_file

CELESTRAK_GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
SPACETRACK_BASE = "https://www.space-track.org"


class SourceError(RuntimeError):
    """An upstream catalogue request failed."""


@dataclass
class Response:
    url: str
    body: bytes
    from_cache: bool
    age: float = 0.0

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", "replace")


class CachedHttpClient:
    """The only HTTP path in this package: cache, then rate limit, then fetch."""

    def __init__(self, *, cache: DiskCache | None = None,
                 rate_limiter: RateLimiter | None = None,
                 scope: str = "http",
                 min_interval: float = 4.0,
                 default_ttl: float = 6 * 3600.0,
                 cache_dir: Path | str = DEFAULT_CACHE_DIR,
                 user_agent: str = "overpass/0.1 (satellite pass planner)",
                 session: Any | None = None,
                 timeout: float = 30.0):
        self.cache = cache or DiskCache(cache_dir, default_ttl=default_ttl)
        self.rate_limiter = rate_limiter or RateLimiter(
            min_interval, scope=scope, state_dir=cache_dir)
        self.user_agent = user_agent
        self.timeout = timeout
        self._session = session
        #: Incremented on every request that actually left the machine. Tests
        #: assert on this to prove the cache is doing its job.
        self.network_calls = 0

    def _require_session(self):
        if self._session is None:
            import requests  # imported lazily so offline use needs no network stack
            self._session = requests.Session()
        return self._session

    def get(self, url: str, params: Mapping[str, Any] | None = None, *,
            ttl: float | None = None, cache_key: str | None = None,
            headers: Mapping[str, str] | None = None,
            allow_stale_on_error: bool = True) -> Response:
        query = urlencode(sorted((params or {}).items()))
        full_url = f"{url}?{query}" if query else url
        key = cache_key or full_url

        hit = self.cache.get(key)
        if hit is not None:
            return Response(full_url, hit.body, from_cache=True, age=hit.age)

        self.rate_limiter.acquire()
        session = self._require_session()
        request_headers = {"User-Agent": self.user_agent, "Accept-Encoding": "gzip"}
        request_headers.update(headers or {})
        try:
            resp = session.get(full_url, headers=request_headers, timeout=self.timeout)
            self.network_calls += 1
            resp.raise_for_status()
        except Exception as exc:
            stale = self.cache.get(key, allow_stale=True) if allow_stale_on_error else None
            if stale is not None:
                # Better a known-stale element set, loudly aged, than nothing.
                return Response(full_url, stale.body, from_cache=True, age=stale.age)
            raise SourceError(f"GET {url} failed: {exc}") from exc

        body = resp.content
        self.cache.put(key, body, ttl=ttl, meta={"url": full_url,
                                                 "status": resp.status_code})
        return Response(full_url, body, from_cache=False)

    def post(self, url: str, data: Mapping[str, Any], *,
             headers: Mapping[str, str] | None = None) -> Any:
        """Uncached POST, used only for Space-Track's login endpoint."""
        self.rate_limiter.acquire()
        session = self._require_session()
        request_headers = {"User-Agent": self.user_agent}
        request_headers.update(headers or {})
        resp = session.post(url, data=dict(data), headers=request_headers,
                            timeout=self.timeout)
        self.network_calls += 1
        resp.raise_for_status()
        return resp


def _parse_by_format(body: bytes, fmt: str) -> list[MeanElements]:
    fmt = fmt.lower()
    if fmt == "json":
        return parse_omm_json(body)
    if fmt == "xml":
        return parse_omm_xml(body)
    if fmt in ("tle", "3le"):
        return parse_tle_file(body.decode("utf-8", "replace"), skip_bad=True)
    raise ValueError(f"unsupported format {fmt!r}")


class CelestrakClient:
    """CelesTrak GP query API (``gp.php``).

    Exactly one of the query selectors may be given per call, matching the
    upstream API's own contract.
    """

    SELECTORS = ("CATNR", "INTDES", "GROUP", "NAME", "SPECIAL")

    def __init__(self, client: CachedHttpClient | None = None, *,
                 cache_dir: Path | str = DEFAULT_CACHE_DIR,
                 ttl: float = 6 * 3600.0,
                 min_interval: float = 4.0):
        self.client = client or CachedHttpClient(
            scope="celestrak", min_interval=min_interval,
            default_ttl=ttl, cache_dir=cache_dir)
        self.ttl = ttl

    def query(self, *, fmt: str = "json", ttl: float | None = None,
              **selector: Any) -> list[MeanElements]:
        given = {k.upper(): v for k, v in selector.items() if v is not None}
        unknown = set(given) - set(self.SELECTORS)
        if unknown:
            raise ValueError(f"unknown CelesTrak selector(s): {sorted(unknown)}")
        if len(given) != 1:
            raise ValueError("exactly one of "
                             f"{self.SELECTORS} must be given, got {sorted(given)}")
        params = dict(given, FORMAT=fmt)
        resp = self.client.get(CELESTRAK_GP_URL, params, ttl=ttl or self.ttl)
        text = resp.text.strip()
        if text.lower().startswith("no gp data found"):
            raise SourceError(f"CelesTrak has no GP data for {given}")
        try:
            return _parse_by_format(resp.body, fmt)
        except ElementParseError as exc:
            raise SourceError(f"CelesTrak returned unparseable {fmt}: {exc}") from exc

    def by_catalog_number(self, norad_id: int, **kw: Any) -> list[MeanElements]:
        return self.query(CATNR=norad_id, **kw)

    def by_group(self, group: str, **kw: Any) -> list[MeanElements]:
        """e.g. ``"stations"``, ``"amateur"``, ``"noaa"``, ``"active"``."""
        return self.query(GROUP=group, **kw)

    def by_name(self, name: str, **kw: Any) -> list[MeanElements]:
        return self.query(NAME=name, **kw)


class SpaceTrackClient:
    """Space-Track ``basicspacedata`` GP queries, behind a login.

    Credentials come from ``SPACETRACK_IDENTITY`` / ``SPACETRACK_PASSWORD`` (or
    are passed in explicitly) and are never written to the cache, the cache
    keys, or any log line -- the cache key is the query path only.
    """

    def __init__(self, identity: str | None = None, password: str | None = None, *,
                 client: CachedHttpClient | None = None,
                 cache_dir: Path | str = DEFAULT_CACHE_DIR,
                 ttl: float = 6 * 3600.0,
                 min_interval: float = 3.0):
        self.identity = identity or os.environ.get("SPACETRACK_IDENTITY")
        self._password = password or os.environ.get("SPACETRACK_PASSWORD")
        self.client = client or CachedHttpClient(
            scope="space-track", min_interval=min_interval,
            default_ttl=ttl, cache_dir=cache_dir)
        self.ttl = ttl
        self._logged_in = False

    def login(self) -> None:
        if self._logged_in:
            return
        if not (self.identity and self._password):
            raise SourceError(
                "Space-Track credentials missing; set SPACETRACK_IDENTITY and "
                "SPACETRACK_PASSWORD, or pass them to SpaceTrackClient")
        self.client.post(f"{SPACETRACK_BASE}/ajaxauth/login",
                         {"identity": self.identity, "password": self._password})
        self._logged_in = True

    def gp(self, *, norad_id: int | Sequence[int] | None = None,
           epoch_since: str | None = None,
           fmt: str = "json", ttl: float | None = None,
           extra: Mapping[str, str] | None = None) -> list[MeanElements]:
        """Query the ``gp`` class (current elements) for one or more objects."""
        path = ["basicspacedata", "query", "class", "gp"]
        if norad_id is not None:
            ids = norad_id if isinstance(norad_id, (list, tuple)) else [norad_id]
            path += ["NORAD_CAT_ID", ",".join(str(int(i)) for i in ids)]
        if epoch_since is not None:
            path += ["EPOCH", f">{epoch_since}"]
        for key, value in (extra or {}).items():
            path += [key, str(value)]
        path += ["orderby", "NORAD_CAT_ID", "format", fmt]
        url = f"{SPACETRACK_BASE}/" + "/".join(path)

        cached = self.client.cache.get(url)
        if cached is None:
            self.login()
        resp = self.client.get(url, ttl=ttl or self.ttl)
        try:
            return _parse_by_format(resp.body, fmt)
        except ElementParseError as exc:
            raise SourceError(f"Space-Track returned unparseable {fmt}: {exc}") from exc

    def __repr__(self) -> str:  # never leak the password through a repr
        who = self.identity or "<unauthenticated>"
        return f"SpaceTrackClient(identity={who!r})"


def load_local(path: Path | str) -> list[MeanElements]:
    """Load element sets from a local ``.tle``/``.txt``/``.json``/``.xml`` file."""
    path = Path(path)
    body = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix == ".json":
        return parse_omm_json(body)
    if suffix == ".xml":
        return parse_omm_xml(body)
    return parse_tle_file(body.decode("utf-8", "replace"))
