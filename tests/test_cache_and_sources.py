"""Cache and rate-limit tests.

No test in this file touches the network. The point of the design is that
being considerate to CelesTrak and Space-Track is structural, so the tests
assert on the structure: a fake session counts how many requests would have
left the machine, and the assertions are about that count.
"""

import json

import pytest

from overpass.ingest.cache import (
    MIN_TTL_SECONDS,
    DiskCache,
    RateLimiter,
    RateLimitExceeded,
)
from overpass.ingest.sources import (
    CELESTRAK_GP_URL,
    CachedHttpClient,
    CelestrakClient,
    SourceError,
    SpaceTrackClient,
)


class FakeClock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt

    def sleep(self, dt):
        self.t += dt


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200):
        self.content = body
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    """Counts requests and serves canned bodies."""

    def __init__(self, body: bytes = b"[]", status: int = 200):
        self.body = body
        self.status = status
        self.requests: list[str] = []
        self.posts: list[tuple[str, dict]] = []

    def get(self, url, headers=None, timeout=None):
        self.requests.append(url)
        if callable(self.body):
            return FakeResponse(self.body(url), self.status)
        return FakeResponse(self.body, self.status)

    def post(self, url, data=None, headers=None, timeout=None):
        self.posts.append((url, dict(data or {})))
        return FakeResponse(b"", 200)


# --- DiskCache ------------------------------------------------------------

def test_cache_round_trip(tmp_path):
    clock = FakeClock()
    cache = DiskCache(tmp_path, default_ttl=3600.0, clock=clock)
    cache.put("k", b"hello")
    entry = cache.get("k")
    assert entry is not None and entry.body == b"hello"
    assert entry.age == pytest.approx(0.0)


def test_cache_expires_after_ttl(tmp_path):
    clock = FakeClock()
    cache = DiskCache(tmp_path, default_ttl=3600.0, clock=clock)
    cache.put("k", b"hello", ttl=600.0)
    clock.advance(599.0)
    assert cache.get("k") is not None
    clock.advance(2.0)
    assert cache.get("k") is None
    # ...but is still recoverable when the upstream is down.
    assert cache.get("k", allow_stale=True).body == b"hello"


def test_cache_refuses_a_ttl_that_would_allow_polling(tmp_path):
    with pytest.raises(ValueError, match="floor"):
        DiskCache(tmp_path, default_ttl=1.0)
    cache = DiskCache(tmp_path, default_ttl=3600.0)
    with pytest.raises(ValueError, match="floor"):
        cache.put("k", b"x", ttl=MIN_TTL_SECONDS - 1)


def test_cache_survives_a_corrupt_metadata_file(tmp_path):
    cache = DiskCache(tmp_path, default_ttl=3600.0)
    cache.put("k", b"hello")
    next(tmp_path.glob("*.meta.json")).write_text("{not json")
    assert cache.get("k") is None


def test_purge_removes_expired_entries(tmp_path):
    clock = FakeClock()
    cache = DiskCache(tmp_path, default_ttl=600.0, clock=clock)
    cache.put("a", b"1")
    cache.put("b", b"2")
    clock.advance(1000.0)
    assert cache.purge() == 2
    assert cache.get("a", allow_stale=True) is None


# --- RateLimiter ----------------------------------------------------------

def test_rate_limiter_enforces_the_interval(tmp_path):
    clock = FakeClock()
    rl = RateLimiter(4.0, scope="test", state_dir=tmp_path,
                     clock=clock, sleep=clock.sleep)
    rl.acquire()
    t0 = clock.t
    rl.acquire()          # must have slept
    assert clock.t - t0 == pytest.approx(4.0)


def test_rate_limiter_can_refuse_instead_of_sleeping(tmp_path):
    clock = FakeClock()
    rl = RateLimiter(4.0, scope="test", state_dir=tmp_path,
                     clock=clock, sleep=clock.sleep)
    rl.acquire()
    with pytest.raises(RateLimitExceeded):
        rl.acquire(block=False)


def test_rate_limiter_state_survives_a_restart(tmp_path):
    """Restarting the process is the usual way accidental hammering happens."""
    clock = FakeClock()
    RateLimiter(4.0, scope="test", state_dir=tmp_path,
                clock=clock, sleep=clock.sleep).acquire()

    fresh = RateLimiter(4.0, scope="test", state_dir=tmp_path,
                        clock=clock, sleep=clock.sleep)
    assert fresh.delay_until_allowed() == pytest.approx(4.0)


def test_rate_limiter_scopes_are_independent(tmp_path):
    clock = FakeClock()
    a = RateLimiter(4.0, scope="celestrak", state_dir=tmp_path,
                    clock=clock, sleep=clock.sleep)
    b = RateLimiter(4.0, scope="space-track", state_dir=tmp_path,
                    clock=clock, sleep=clock.sleep)
    a.acquire()
    assert b.delay_until_allowed() == 0.0


# --- CachedHttpClient -----------------------------------------------------

def _client(tmp_path, session, clock):
    return CachedHttpClient(
        cache=DiskCache(tmp_path, default_ttl=3600.0, clock=clock),
        rate_limiter=RateLimiter(4.0, scope="t", state_dir=tmp_path,
                                 clock=clock, sleep=clock.sleep),
        session=session)


def test_second_request_inside_the_ttl_never_reaches_the_network(tmp_path):
    clock, session = FakeClock(), FakeSession(b"body")
    client = _client(tmp_path, session, clock)

    first = client.get("https://example.test/gp", {"CATNR": 25544})
    second = client.get("https://example.test/gp", {"CATNR": 25544})

    assert first.from_cache is False and second.from_cache is True
    assert first.body == second.body == b"body"
    assert client.network_calls == 1
    assert len(session.requests) == 1


def test_cache_key_ignores_parameter_ordering(tmp_path):
    clock, session = FakeClock(), FakeSession(b"body")
    client = _client(tmp_path, session, clock)
    client.get("https://example.test/gp", {"A": 1, "B": 2})
    client.get("https://example.test/gp", {"B": 2, "A": 1})
    assert client.network_calls == 1


def test_request_after_expiry_does_reach_the_network(tmp_path):
    clock, session = FakeClock(), FakeSession(b"body")
    client = _client(tmp_path, session, clock)
    client.get("https://example.test/gp", {"CATNR": 25544})
    clock.advance(3601.0)
    resp = client.get("https://example.test/gp", {"CATNR": 25544})
    assert resp.from_cache is False
    assert client.network_calls == 2


def test_stale_cache_is_served_when_upstream_fails(tmp_path):
    clock, session = FakeClock(), FakeSession(b"good")
    client = _client(tmp_path, session, clock)
    client.get("https://example.test/gp")
    clock.advance(7200.0)
    session.status = 503
    resp = client.get("https://example.test/gp")
    assert resp.body == b"good"
    assert resp.from_cache is True
    assert resp.age == pytest.approx(7200.0)


def test_upstream_failure_with_no_cache_raises(tmp_path):
    clock, session = FakeClock(), FakeSession(b"", status=500)
    client = _client(tmp_path, session, clock)
    with pytest.raises(SourceError):
        client.get("https://example.test/gp")


# --- CelestrakClient ------------------------------------------------------

def test_celestrak_builds_the_gp_query(tmp_path, fixtures):
    clock = FakeClock()
    body = (fixtures / "iss_omm.json").read_bytes()
    session = FakeSession(body)
    client = CelestrakClient(_client(tmp_path, session, clock))

    els = client.by_catalog_number(25544)
    assert len(els) == 1 and els[0].norad_id == 25544
    assert session.requests[0].startswith(CELESTRAK_GP_URL)
    assert "CATNR=25544" in session.requests[0]
    assert "FORMAT=json" in session.requests[0]


def test_celestrak_accepts_exactly_one_selector(tmp_path, fixtures):
    clock = FakeClock()
    client = CelestrakClient(_client(tmp_path, FakeSession(b"[]"), clock))
    with pytest.raises(ValueError, match="exactly one"):
        client.query()
    with pytest.raises(ValueError, match="exactly one"):
        client.query(CATNR=25544, GROUP="stations")
    with pytest.raises(ValueError, match="unknown"):
        client.query(SATNAME="ISS")


def test_celestrak_tle_format_is_parsed_too(tmp_path, fixtures):
    clock = FakeClock()
    session = FakeSession((fixtures / "iss.tle").read_bytes())
    client = CelestrakClient(_client(tmp_path, session, clock))
    els = client.by_group("stations", fmt="tle")
    assert els[0].name == "ISS (ZARYA)"


def test_celestrak_empty_result_is_an_error_not_an_empty_list(tmp_path):
    clock = FakeClock()
    session = FakeSession(b"No GP data found")
    client = CelestrakClient(_client(tmp_path, session, clock))
    with pytest.raises(SourceError, match="no GP data"):
        client.by_catalog_number(99999)


def test_celestrak_repeat_query_is_served_from_cache(tmp_path, fixtures):
    clock = FakeClock()
    session = FakeSession((fixtures / "iss_omm.json").read_bytes())
    http = _client(tmp_path, session, clock)
    client = CelestrakClient(http)
    client.by_catalog_number(25544)
    client.by_catalog_number(25544)
    client.by_catalog_number(25544)
    assert http.network_calls == 1


# --- SpaceTrackClient -----------------------------------------------------

def test_spacetrack_logs_in_once_then_queries(tmp_path, fixtures):
    clock = FakeClock()
    session = FakeSession((fixtures / "iss_omm.json").read_bytes())
    st = SpaceTrackClient("me@example.test", "hunter2",
                          client=_client(tmp_path, session, clock))
    els = st.gp(norad_id=25544)

    assert els[0].norad_id == 25544
    assert len(session.posts) == 1
    assert session.posts[0][0].endswith("/ajaxauth/login")
    assert "class/gp/NORAD_CAT_ID/25544" in session.requests[0]
    assert "format/json" in session.requests[0]


def test_spacetrack_cache_hit_skips_the_login_entirely(tmp_path, fixtures):
    clock = FakeClock()
    session = FakeSession((fixtures / "iss_omm.json").read_bytes())
    http = _client(tmp_path, session, clock)
    SpaceTrackClient("me@example.test", "pw", client=http).gp(norad_id=25544)
    assert len(session.posts) == 1

    # A fresh client (as after a restart) with a warm cache must not log in.
    session.posts.clear()
    fresh_http = _client(tmp_path, session, clock)
    SpaceTrackClient("me@example.test", "pw", client=fresh_http).gp(norad_id=25544)
    assert session.posts == []
    assert fresh_http.network_calls == 0


def test_spacetrack_without_credentials_says_so(tmp_path, monkeypatch):
    monkeypatch.delenv("SPACETRACK_IDENTITY", raising=False)
    monkeypatch.delenv("SPACETRACK_PASSWORD", raising=False)
    clock = FakeClock()
    st = SpaceTrackClient(client=_client(tmp_path, FakeSession(), clock))
    with pytest.raises(SourceError, match="SPACETRACK_IDENTITY"):
        st.gp(norad_id=25544)


def test_spacetrack_never_leaks_the_password(tmp_path):
    clock = FakeClock()
    st = SpaceTrackClient("me@example.test", "hunter2",
                          client=_client(tmp_path, FakeSession(), clock))
    assert "hunter2" not in repr(st)
    assert "me@example.test" in repr(st)


def test_credentials_are_not_written_into_cache_keys(tmp_path, fixtures):
    clock = FakeClock()
    session = FakeSession((fixtures / "iss_omm.json").read_bytes())
    http = _client(tmp_path, session, clock)
    SpaceTrackClient("me@example.test", "hunter2", client=http).gp(norad_id=25544)
    for meta_path in tmp_path.glob("*.meta.json"):
        blob = json.dumps(json.loads(meta_path.read_text()))
        assert "hunter2" not in blob
        assert "me@example.test" not in blob
