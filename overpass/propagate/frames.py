"""Reference frames, time scales, and the TEME -> ITRF -> geodetic chain.

This is the module the whole tool stands on, so it is worth being explicit
about what is going on.

SGP4 does not produce inertial J2000/GCRF coordinates. It produces TEME (True
Equator, Mean Equinox), a frame that exists essentially because the original
SGP4 implementation used it and the element sets are fitted in it. Treating a
TEME vector as J2000 produces a ground track that looks completely reasonable
and is wrong by roughly the accumulated precession since J2000 -- degrees --
which shows up as look angles that are quietly off and pass times that are out
by a minute or more. Every state vector in this package therefore carries its
frame in its *type*, and the conversion functions refuse anything else.

The chain::

    TEME  --(rotate about Z by GMST)-->  PEF
    PEF   --(polar motion, xp/yp)------>  ITRF
    ITRF  --(WGS84 ellipsoid)---------->  geodetic lat/lon/alt

Time scales. GMST is a function of UT1, not UTC. UT1 tracks the actual
rotation of the Earth; UTC is atomic time kept within 0.9 s of UT1 by leap
seconds. Because leap seconds exist, UTC is never more than 0.9 s from UT1, and
0.9 s of Earth rotation is 13.5 arcseconds -- about 4 milli-degrees of
longitude, or ~400 m of ground track at the equator, or well under a
hundredth of a degree of azimuth at any realistic slant range. So this module
defaults DUT1 to zero and treats UTC as UT1, which is entirely adequate for
pass planning and nowhere near adequate for orbit determination. The hook is
there (:class:`EOP`) if you ever need it; leap seconds never enter explicitly
precisely *because* we are using UTC as a stand-in for UT1 rather than
converting through TAI.

Polar motion is likewise a hook. xp and yp are a few tenths of an arcsecond,
which moves a LEO satellite's sub-point by around ten metres. It is implemented
exactly rather than by small-angle approximation so that supplying real EOP
gives the right answer, but the default of zero costs nothing you can measure
from a rooftop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import ClassVar, Iterable, Sequence

import numpy as np

# --- constants ------------------------------------------------------------

#: WGS84 semi-major axis, km. Geodetic output uses WGS84 even though SGP4
#: propagates on WGS72; the ellipsoids differ by about 2 m in ``a``, far below
#: SGP4's own error, and every map and GPS receiver the club owns is WGS84.
WGS84_A_KM = 6378.137
WGS84_F = 1.0 / 298.257223563
WGS84_B_KM = WGS84_A_KM * (1.0 - WGS84_F)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

#: Earth rotation rate, rad/s (IERS nominal mean value).
EARTH_ROTATION_RATE = 7.292115146706979e-5

J2000_JD = 2451545.0
SECONDS_PER_DAY = 86400.0


class FrameError(TypeError):
    """A state vector was handed to a conversion that does not accept its frame."""


class Frame(str, Enum):
    TEME = "TEME"   # True Equator, Mean Equinox -- what SGP4 emits
    PEF = "PEF"     # Pseudo Earth Fixed -- TEME rotated by GMST
    ITRF = "ITRF"   # International Terrestrial Reference Frame -- PEF + polar motion
    GCRF = "GCRF"   # Geocentric Celestial RF -- quasi-inertial; NOT what SGP4 emits


@dataclass(frozen=True)
class EOP:
    """Earth orientation parameters.

    All default to zero, which is the honest choice for a tool that does not
    download IERS bulletins. See the module docstring for what that costs.
    """

    dut1: float = 0.0   # UT1 - UTC, seconds
    xp: float = 0.0     # polar motion, radians
    yp: float = 0.0     # polar motion, radians
    lod: float = 0.0    # length-of-day excess, seconds


DEFAULT_EOP = EOP()


# --- time -----------------------------------------------------------------

def julian_date(when: datetime | Sequence[datetime]):
    """UTC datetime(s) to a (whole-day, fraction) Julian date pair.

    Splitting the JD keeps the fractional part at full double precision, which
    matters once you are refining an AOS to sub-second.
    """
    if isinstance(when, datetime):
        return _julian_date_one(when)
    jds, frs = zip(*(_julian_date_one(w) for w in when))
    return np.asarray(jds, dtype=float), np.asarray(frs, dtype=float)


def _julian_date_one(when: datetime) -> tuple[float, float]:
    if when.tzinfo is None:
        raise ValueError("naive datetime; times must be timezone-aware UTC")
    when = when.astimezone(timezone.utc)
    y, m = when.year, when.month
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    jd = (math.floor(365.25 * (y + 4716))
          + math.floor(30.6001 * (m + 1))
          + when.day + b - 1524.5)
    fr = ((when.hour * 3600 + when.minute * 60 + when.second
           + when.microsecond * 1e-6) / SECONDS_PER_DAY)
    return jd, fr


def gmst(jd_ut1, fr_ut1=0.0):
    """Greenwich Mean Sidereal Time in radians, IAU-82 (Vallado's ``gstime``).

    This is the angle TEME must be rotated through to reach PEF. It is the
    *mean* sidereal angle -- no equation of the equinoxes -- because TEME is
    referred to the mean equinox.
    """
    jd_ut1 = np.asarray(jd_ut1, dtype=float)
    fr_ut1 = np.asarray(fr_ut1, dtype=float)
    t = ((jd_ut1 - J2000_JD) + fr_ut1) / 36525.0
    seconds = (-6.2e-6 * t ** 3
               + 0.093104 * t ** 2
               + (876600.0 * 3600.0 + 8640184.812866) * t
               + 67310.54841)
    # 1 second of time is 1/240 of a degree of rotation.
    theta = np.deg2rad(seconds / 240.0) % (2.0 * math.pi)
    return np.where(theta < 0.0, theta + 2.0 * math.pi, theta)


def utc_to_ut1(jd: np.ndarray, fr: np.ndarray, eop: EOP = DEFAULT_EOP):
    """Apply DUT1. With the default EOP this is the identity, deliberately."""
    return jd, fr + eop.dut1 / SECONDS_PER_DAY


# --- state vectors --------------------------------------------------------

@dataclass(frozen=True)
class State:
    """A time series of position/velocity samples in one, named, frame.

    Always a series: ``position_km`` and ``velocity_km_s`` are ``(N, 3)``.
    Single samples are a series of length one, which keeps exactly one code
    path through the frame conversions and the look-angle maths.

    ``frame`` is a class attribute, not a field, so there is no way to build an
    untagged state and no way to relabel one without going through a
    conversion. The concrete subclasses below are the only constructible types.
    """

    FRAME: ClassVar[Frame]

    times: tuple[datetime, ...]
    position_km: np.ndarray          # (N, 3)
    velocity_km_s: np.ndarray        # (N, 3)
    #: Days between the element-set epoch and each sample. Carried on every
    #: propagation result so no caller can forget to ask (CLAUDE.md rule 3).
    epoch_age_days: np.ndarray       # (N,)

    def __post_init__(self) -> None:
        r = np.atleast_2d(np.asarray(self.position_km, dtype=float))
        v = np.atleast_2d(np.asarray(self.velocity_km_s, dtype=float))
        age = np.atleast_1d(np.asarray(self.epoch_age_days, dtype=float))
        if r.shape != v.shape or r.ndim != 2 or r.shape[1] != 3:
            raise ValueError(f"position/velocity must be (N, 3); got {r.shape}, {v.shape}")
        if len(self.times) != r.shape[0]:
            raise ValueError(
                f"{len(self.times)} times but {r.shape[0]} samples")
        if age.shape[0] != r.shape[0]:
            raise ValueError(f"{age.shape[0]} epoch ages but {r.shape[0]} samples")
        for t in self.times:
            if t.tzinfo is None:
                raise ValueError("naive datetime; times must be timezone-aware UTC")
        object.__setattr__(self, "position_km", r)
        object.__setattr__(self, "velocity_km_s", v)
        object.__setattr__(self, "epoch_age_days", age)

    @property
    def frame(self) -> Frame:
        return self.FRAME

    def __len__(self) -> int:
        return self.position_km.shape[0]

    def __getitem__(self, index) -> "State":
        idx = [index] if isinstance(index, int) else index
        times = tuple(np.asarray(self.times, dtype=object)[idx].tolist()) \
            if not isinstance(index, int) else (self.times[index],)
        return type(self)(times=times,
                          position_km=self.position_km[idx],
                          velocity_km_s=self.velocity_km_s[idx],
                          epoch_age_days=self.epoch_age_days[idx])

    @property
    def range_km(self) -> np.ndarray:
        """Geocentric distance of each sample."""
        return np.linalg.norm(self.position_km, axis=1)

    @property
    def epoch_age_status(self) -> str:
        """Worst-case freshness band across the series."""
        from ..ingest.elements import EPOCH_AGE_STALE_DAYS, EPOCH_AGE_WARN_DAYS
        worst = float(np.max(np.abs(self.epoch_age_days)))
        if worst >= EPOCH_AGE_STALE_DAYS:
            return "stale"
        if worst >= EPOCH_AGE_WARN_DAYS:
            return "aging"
        return "fresh"

    @classmethod
    def single(cls, when: datetime, position_km, velocity_km_s,
               epoch_age_days: float = 0.0) -> "State":
        return cls(times=(when,),
                   position_km=np.asarray(position_km, dtype=float).reshape(1, 3),
                   velocity_km_s=np.asarray(velocity_km_s, dtype=float).reshape(1, 3),
                   epoch_age_days=np.asarray([epoch_age_days], dtype=float))

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(frame={self.FRAME.value}, n={len(self)}, "
                f"t0={self.times[0].isoformat() if self.times else None}, "
                f"age={self.epoch_age_status})")


class TEMEState(State):
    """What SGP4 returns. Not inertial-J2000, not Earth-fixed."""
    FRAME = Frame.TEME


class PEFState(State):
    """TEME rotated about Z by GMST. Earth-fixed apart from polar motion."""
    FRAME = Frame.PEF


class ITRFState(State):
    """Earth-fixed. The only frame geodetic conversion will accept."""
    FRAME = Frame.ITRF


def _require(state: State, want: type) -> None:
    if not isinstance(state, want):
        raise FrameError(
            f"expected a {want.FRAME.value} state, got "
            f"{getattr(state, 'FRAME', None) or type(state).__name__}. "
            "SGP4 output is TEME and must be converted before use; see "
            "overpass/propagate/frames.py.")


# --- rotations ------------------------------------------------------------

def rot1(theta):
    """Rotation of the coordinate frame about X by ``theta`` (radians)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, c, s],
                     [0.0, -s, c]])


def rot2(theta):
    """Rotation of the coordinate frame about Y by ``theta`` (radians)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, -s],
                     [0.0, 1.0, 0.0],
                     [s, 0.0, c]])


def rot3(theta):
    """Rotation of the coordinate frame about Z by ``theta`` (radians)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s, 0.0],
                     [-s, c, 0.0],
                     [0.0, 0.0, 1.0]])


# --- the chain ------------------------------------------------------------

def teme_to_pef(state: TEMEState, eop: EOP = DEFAULT_EOP) -> PEFState:
    """Rotate TEME into the pseudo-Earth-fixed frame through GMST.

    The velocity picks up the ``-omega x r`` term: PEF is a rotating frame, and
    forgetting this is the second-most-common frame bug after ignoring TEME
    altogether. It shows up as a range rate wrong by hundreds of m/s, i.e. a
    Doppler curve with the wrong amplitude.
    """
    _require(state, TEMEState)
    jd, fr = julian_date(list(state.times))
    jd, fr = utc_to_ut1(np.atleast_1d(jd), np.atleast_1d(fr), eop)
    theta = np.atleast_1d(gmst(jd, fr))

    cos_t, sin_t = np.cos(theta), np.sin(theta)
    x, y, z = state.position_km.T
    vx, vy, vz = state.velocity_km_s.T

    r_pef = np.stack([cos_t * x + sin_t * y,
                      -sin_t * x + cos_t * y,
                      z], axis=1)
    v_rot = np.stack([cos_t * vx + sin_t * vy,
                      -sin_t * vx + cos_t * vy,
                      vz], axis=1)

    omega = EARTH_ROTATION_RATE * (1.0 - eop.lod / SECONDS_PER_DAY)
    # omega x r for omega = [0, 0, w]
    omega_cross_r = np.stack([-omega * r_pef[:, 1],
                              omega * r_pef[:, 0],
                              np.zeros_like(r_pef[:, 2])], axis=1)
    return PEFState(times=state.times,
                    position_km=r_pef,
                    velocity_km_s=v_rot - omega_cross_r,
                    epoch_age_days=state.epoch_age_days)


def pef_to_itrf(state: PEFState, eop: EOP = DEFAULT_EOP) -> ITRFState:
    """Apply polar motion. With the default EOP this is the identity."""
    _require(state, PEFState)
    if eop.xp == 0.0 and eop.yp == 0.0:
        return ITRFState(times=state.times,
                         position_km=state.position_km.copy(),
                         velocity_km_s=state.velocity_km_s.copy(),
                         epoch_age_days=state.epoch_age_days)
    w_inv = rot2(-eop.xp) @ rot1(-eop.yp)
    return ITRFState(times=state.times,
                     position_km=state.position_km @ w_inv.T,
                     velocity_km_s=state.velocity_km_s @ w_inv.T,
                     epoch_age_days=state.epoch_age_days)


def teme_to_itrf(state: TEMEState, eop: EOP = DEFAULT_EOP) -> ITRFState:
    """The full chain, which is what callers should normally use."""
    return pef_to_itrf(teme_to_pef(state, eop), eop)


# --- geodetic -------------------------------------------------------------

@dataclass(frozen=True)
class Geodetic:
    """Position on the WGS84 ellipsoid. Radians internally, degrees at the edge."""

    latitude: np.ndarray      # rad, geodetic (not geocentric)
    longitude: np.ndarray     # rad, east positive, wrapped to (-pi, pi]
    altitude_km: np.ndarray   # above the ellipsoid, not above terrain

    @property
    def latitude_deg(self) -> np.ndarray:
        return np.rad2deg(self.latitude)

    @property
    def longitude_deg(self) -> np.ndarray:
        return np.rad2deg(self.longitude)

    def __len__(self) -> int:
        return int(np.size(self.altitude_km))


def itrf_to_geodetic(state: ITRFState) -> Geodetic:
    """Earth-fixed Cartesian to WGS84 geodetic, Olson's closed-form method.

    Refuses anything that is not ITRF. This is the function that most directly
    punishes a frame error, so it is also the one that most needs the guard.

    Olson, D. K. (1996), "Converting Earth-Centered, Earth-Fixed Coordinates to
    Geodetic Coordinates", IEEE Trans. Aerospace and Electronic Systems 32(1).
    Non-iterative and accurate to well under a millimetre for any altitude a
    satellite or balloon will occupy. The naive spherical-Earth shortcut
    (``alt = |r| - R``) is wrong by up to 21 km of altitude and ~0.19 degrees
    of latitude at mid-latitudes, which is why it is not used here.
    """
    _require(state, ITRFState)
    return ecef_to_geodetic(state.position_km)


def ecef_to_geodetic(position_km) -> Geodetic:
    """Olson's algorithm on a raw ``(N, 3)`` array of Earth-fixed km."""
    r = np.atleast_2d(np.asarray(position_km, dtype=float))
    x, y, z = r[:, 0], r[:, 1], r[:, 2]

    a = WGS84_A_KM
    e2 = WGS84_E2
    a1 = a * e2
    a2 = a1 * a1
    a3 = a1 * e2 / 2.0
    a4 = 2.5 * a2
    a5 = a1 + a3
    a6 = 1.0 - e2

    zp = np.abs(z)
    w2 = x * x + y * y
    w = np.sqrt(w2)
    z2 = z * z
    r2 = w2 + z2
    rad = np.sqrt(r2)

    if np.any(rad < 100.0):
        raise ValueError("position is inside the Earth; refusing to invert")

    lon = np.arctan2(y, x)
    s2 = z2 / r2
    c2 = w2 / r2
    u = a2 / rad
    v = a3 - a4 / rad

    lat = np.empty_like(rad)
    s = np.empty_like(rad)
    c = np.empty_like(rad)

    # Two branches so the trig function used is always the well-conditioned one.
    near_equator = c2 > 0.3
    if np.any(near_equator):
        i = near_equator
        s[i] = (zp[i] / rad[i]) * (1.0 + c2[i] * (a1 + u[i] + s2[i] * v[i]) / rad[i])
        lat[i] = np.arcsin(s[i])
        c[i] = np.sqrt(1.0 - s[i] * s[i])
    if np.any(~near_equator):
        i = ~near_equator
        c[i] = (w[i] / rad[i]) * (1.0 - s2[i] * (a5 - u[i] - c2[i] * v[i]) / rad[i])
        lat[i] = np.arccos(c[i])
        s[i] = np.sqrt(1.0 - c[i] * c[i])

    g = 1.0 - e2 * s * s
    rg = a / np.sqrt(g)
    rf = a6 * rg
    u = w - rg * c
    v = zp - rf * s
    f = c * u + s * v
    m = c * v - s * u
    p = m / (rf / g + f)

    lat = lat + p
    alt = f + m * p / 2.0
    lat = np.where(z < 0.0, -lat, lat)

    lon = (lon + math.pi) % (2.0 * math.pi) - math.pi
    return Geodetic(latitude=lat, longitude=lon, altitude_km=alt)


def geodetic_to_ecef(latitude, longitude, altitude_km) -> np.ndarray:
    """WGS84 geodetic to Earth-fixed Cartesian km. Exact, no approximation."""
    lat = np.atleast_1d(np.asarray(latitude, dtype=float))
    lon = np.atleast_1d(np.asarray(longitude, dtype=float))
    alt = np.atleast_1d(np.asarray(altitude_km, dtype=float))

    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    # Radius of curvature in the prime vertical.
    n = WGS84_A_KM / np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    return np.stack([(n + alt) * cos_lat * np.cos(lon),
                     (n + alt) * cos_lat * np.sin(lon),
                     (n * (1.0 - WGS84_E2) + alt) * sin_lat], axis=1)


def subpoint(state: TEMEState | ITRFState, eop: EOP = DEFAULT_EOP) -> Geodetic:
    """Ground track point, accepting either end of the chain but never a guess."""
    if isinstance(state, TEMEState):
        state = teme_to_itrf(state, eop)
    return itrf_to_geodetic(state)
