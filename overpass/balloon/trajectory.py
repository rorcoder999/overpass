"""A balloon's position over time, in the shape everything downstream expects.

This is the whole point of the balloon module. A high-altitude balloon is not
in orbit and never will be, but every question the ground station asks about it
-- where do I point, how far is it, when will I lose it, will the link close --
is answered by the same code that answers those questions for a satellite. The
only thing that differs is where the positions come from.

So :class:`BalloonTrajectory` implements
:class:`~overpass.propagate.source.PositionSource`, exactly as
:class:`~overpass.propagate.sgp4_wrapper.SGP4Propagator` does, and returns
:class:`~overpass.propagate.frames.ITRFState`. A balloon's natural frame *is*
Earth-fixed -- it is carried along by the atmosphere, which is carried along by
the Earth -- so unlike SGP4 there is no rotation to get wrong. The frame tag
still travels with the state, because the consumer has no business knowing
which kind of object it was handed.

Interpolation is shape-preserving (PCHIP) rather than a natural cubic spline.
That matters at burst: the vertical velocity flips from +5 m/s to -40 m/s in
under a second, and a cubic spline would ring around that discontinuity and
invent a few hundred metres of altitude that never existed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..propagate.frames import (
    Geodetic,
    ITRFState,
    ecef_to_geodetic,
    geodetic_to_ecef,
)
from ..propagate.sgp4_wrapper import EpochAge

#: Telemetry older than this is worth a warning: a balloon at 20 m/s has moved
#: 1.2 km in a minute, and the chase car has moved too.
TELEMETRY_WARN_SECONDS = 60.0
TELEMETRY_STALE_SECONDS = 300.0


class OutsideFlight(ValueError):
    """Asked for a position outside the times the trajectory covers."""


def describe_telemetry_age(seconds: float) -> EpochAge:
    """The balloon analogue of element-set age, with the same shape.

    Same reasoning as the TLE version: a prediction from stale data is wrong in
    a way that looks entirely fine, so the age travels with every result rather
    than being something the caller has to remember to ask for.
    """
    age = abs(seconds)
    if age >= TELEMETRY_STALE_SECONDS:
        return EpochAge(seconds / 86400.0, "stale",
                        f"last fix was {age / 60:.1f} minutes ago: at a typical "
                        "descent rate the payload has moved several kilometres "
                        "since, and the landing prediction is a guess")
    if age >= TELEMETRY_WARN_SECONDS:
        return EpochAge(seconds / 86400.0, "aging",
                        f"last fix was {age:.0f} s ago")
    return EpochAge(seconds / 86400.0, "fresh", f"last fix was {age:.0f} s ago")


@dataclass(frozen=True)
class Fix:
    """One position report: what a GPS tracker sends down."""

    time: datetime
    latitude: float        # rad
    longitude: float       # rad
    altitude_m: float

    @classmethod
    def from_degrees(cls, time: datetime, latitude_deg: float,
                     longitude_deg: float, altitude_m: float) -> "Fix":
        if time.tzinfo is None:
            raise ValueError("naive datetime; times must be timezone-aware UTC")
        return cls(time, math.radians(latitude_deg), math.radians(longitude_deg),
                   altitude_m)

    @property
    def latitude_deg(self) -> float:
        return math.degrees(self.latitude)

    @property
    def longitude_deg(self) -> float:
        return math.degrees(self.longitude)


class BalloonTrajectory:
    """A flight path, sampled and interpolated. Satisfies ``PositionSource``.

    Built either from a predicted profile (:mod:`overpass.balloon.flight`) or
    from telemetry (:meth:`from_fixes`). Downstream code cannot tell which, and
    that is deliberate: the chase-car view should work identically whether the
    flight is still on paper or already in the air.
    """

    def __init__(self, name: str, fixes: Sequence[Fix], *,
                 predicted: bool = False):
        fixes = sorted(fixes, key=lambda f: f.time)
        if len(fixes) < 2:
            raise ValueError("a trajectory needs at least two fixes")
        for a, b in zip(fixes, fixes[1:]):
            if a.time == b.time:
                raise ValueError(f"duplicate fix at {a.time.isoformat()}")

        self.name = name
        self.fixes = tuple(fixes)
        self.predicted = predicted
        self.start = fixes[0].time
        self.stop = fixes[-1].time

        seconds = np.array([(f.time - self.start).total_seconds() for f in fixes])
        ecef = np.vstack([
            geodetic_to_ecef(f.latitude, f.longitude, f.altitude_m / 1000.0)[0]
            for f in fixes])

        # Shape-preserving, so burst does not make the interpolant ring.
        self._seconds = seconds
        self._position = PchipInterpolator(seconds, ecef, axis=0,
                                           extrapolate=False)
        self._velocity = self._position.derivative()

    # --- PositionSource ---------------------------------------------------

    @property
    def norad_id(self) -> int:
        """Balloons have no catalogue number. Zero, not a fake one."""
        return 0

    def at(self, when: datetime) -> ITRFState:
        return self.at_many([when])

    def at_many(self, times: Sequence[datetime]) -> ITRFState:
        times = list(times)
        if not times:
            raise ValueError("no times given")
        for t in times:
            if t.tzinfo is None:
                raise ValueError("naive datetime; times must be timezone-aware UTC")
            if not self.start <= t <= self.stop:
                raise OutsideFlight(
                    f"{t.isoformat()} is outside the flight "
                    f"({self.start.isoformat()} to {self.stop.isoformat()}). "
                    "Extrapolating a balloon trajectory past its last fix is "
                    "how landing predictions end up in the next district; "
                    "extend the profile or wait for more telemetry.")

        seconds = np.array([(t - self.start).total_seconds() for t in times])
        position_km = np.atleast_2d(self._position(seconds))
        velocity_km_s = np.atleast_2d(self._velocity(seconds))
        ages = np.array([(t - self.fixes[-1].time).total_seconds() / 86400.0
                         for t in times])
        return ITRFState(times=tuple(times), position_km=position_km,
                         velocity_km_s=velocity_km_s, epoch_age_days=ages)

    def epoch_age(self, when: datetime) -> EpochAge:
        """Seconds since the last fix, as a band and a sentence."""
        if self.predicted:
            return EpochAge(0.0, "fresh",
                            "predicted profile, not telemetry: accuracy is set "
                            "by the wind forecast, not by data age")
        return describe_telemetry_age((when - self.fixes[-1].time).total_seconds())

    # --- convenience ------------------------------------------------------

    @classmethod
    def from_fixes(cls, name: str, fixes: Sequence[Fix]) -> "BalloonTrajectory":
        """From telemetry: a real flight, already in the air."""
        return cls(name, fixes, predicted=False)

    @classmethod
    def from_degrees(cls, name: str,
                     samples: Sequence[tuple[datetime, float, float, float]],
                     **kw) -> "BalloonTrajectory":
        return cls(name, [Fix.from_degrees(*s) for s in samples], **kw)

    def geodetic(self, times: Sequence[datetime] | None = None) -> Geodetic:
        """The flight path as latitude/longitude/altitude."""
        state = self.at_many(list(times) if times is not None
                             else [f.time for f in self.fixes])
        return ecef_to_geodetic(state.position_km)

    def altitude_m(self, when: datetime) -> float:
        return float(self.geodetic([when]).altitude_km[0]) * 1000.0

    def vertical_rate_m_s(self, when: datetime) -> float:
        """Positive climbing. The sign flip is how you detect burst."""
        state = self.at(when)
        up = state.position_km[0] / np.linalg.norm(state.position_km[0])
        return float(state.velocity_km_s[0] @ up) * 1000.0

    @property
    def duration(self) -> timedelta:
        return self.stop - self.start

    @property
    def burst_time(self) -> datetime | None:
        """When the vertical rate changes sign, or None if it never does."""
        rates = np.array([self.vertical_rate_m_s(f.time)
                          for f in self.fixes[1:-1]])
        crossings = np.nonzero(np.diff(np.sign(rates)))[0]
        if crossings.size == 0:
            return None
        return self.fixes[int(crossings[0]) + 1].time

    @property
    def apogee(self) -> tuple[datetime, float]:
        """(time, altitude in metres) of the highest fix."""
        altitudes = np.array([f.altitude_m for f in self.fixes])
        i = int(np.argmax(altitudes))
        return self.fixes[i].time, float(altitudes[i])

    @property
    def landing(self) -> Fix:
        return self.fixes[-1]

    def summary(self) -> str:
        apogee_time, apogee_m = self.apogee
        kind = "predicted" if self.predicted else "telemetry"
        return (f"{self.name} ({kind}): {self.start.strftime('%Y-%m-%d %H:%M:%S')} "
                f"to {self.stop.strftime('%H:%M:%S')}, "
                f"{self.duration.total_seconds() / 60:.0f} min, apogee "
                f"{apogee_m / 1000:.1f} km at "
                f"{apogee_time.strftime('%H:%M:%S')}, landing "
                f"{self.landing.latitude_deg:.4f}, {self.landing.longitude_deg:.4f}")

    def __len__(self) -> int:
        return len(self.fixes)

    def __repr__(self) -> str:
        return f"BalloonTrajectory({self.summary()})"
