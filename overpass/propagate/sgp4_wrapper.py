"""Reference SGP4/SDP4, wrapped so its output is impossible to mislabel.

This deliberately does *not* implement SGP4. The deep-space SDP4 branch, the
12- and 24-hour resonance terms, and the lunar-solar periodics are genuinely
hard, and every from-scratch reimplementation gets some corner of them wrong.
Vallado's reference implementation, as wrapped by the ``sgp4`` package, is the
professional choice. The hand-written propagators in :mod:`kepler` and
:mod:`j2` exist to build understanding and are measured against this one, never
substituted for it.

What this module adds on top of the reference:

* the output is a :class:`~overpass.propagate.frames.TEMEState`, so it cannot
  be fed to a geodetic or topocentric routine without an explicit conversion;
* every sample carries its element-set epoch age in days;
* SGP4's integer error codes become exceptions with the actual message.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Sequence

import numpy as np
from sgp4.api import Satrec, WGS72, WGS84

from ..ingest.elements import (
    EPOCH_AGE_STALE_DAYS,
    EPOCH_AGE_WARN_DAYS,
    MeanElements,
)
from .frames import TEMEState, julian_date

#: SGP4 was fitted with WGS72 and the element sets are consistent with it.
#: Using WGS84 here would be a subtle, plausible-looking error.
GRAVITY_MODELS = {"wgs72": WGS72, "wgs84": WGS84}

#: SGP4 error codes, from Vallado's ``sgp4.cpp``.
SGP4_ERRORS = {
    1: "mean eccentricity out of range (e >= 1.0 or e < -0.001)",
    2: "mean motion less than zero",
    3: "perturbed eccentricity out of range (e < 0 or e > 1)",
    4: "semi-latus rectum < 0",
    5: "epoch elements are sub-orbital",
    6: "satellite has decayed",
}

#: 1949 December 31 00:00 UT, the origin sgp4init expects for its epoch.
_SGP4_EPOCH = datetime(1949, 12, 31, 0, 0, 0, tzinfo=timezone.utc)
_SGP4_EPOCH_JD = 2433281.5


class PropagationError(RuntimeError):
    """SGP4 refused to produce a state vector."""

    def __init__(self, code: int, when: datetime, norad_id: int):
        self.code = code
        self.when = when
        self.norad_id = norad_id
        detail = SGP4_ERRORS.get(code, f"unknown error code {code}")
        super().__init__(
            f"SGP4 error {code} for object {norad_id} at {when.isoformat()}: {detail}")


class StaleElementsWarning(UserWarning):
    """Propagating far from the element-set epoch."""


@dataclass(frozen=True)
class EpochAge:
    """How far a propagation reached from its element set, and what that means."""

    days: float
    status: str          # "fresh" | "aging" | "stale"
    message: str

    def __str__(self) -> str:
        return self.message


def describe_epoch_age(days: float) -> EpochAge:
    """Turn an epoch age into a band plus a sentence a user can act on.

    The error growth quoted here is the conventional rule of thumb for LEO:
    SGP4's mean-element theory drifts on the order of a kilometre or two per
    day from epoch, dominated by unmodelled drag variation, and along-track
    error is what turns into pass-time error.
    """
    a = abs(days)
    direction = "before" if days < 0 else "after"
    if a >= EPOCH_AGE_STALE_DAYS:
        return EpochAge(days, "stale",
                        f"element set is {a:.1f} days old ({direction} epoch): "
                        "along-track error is likely tens of kilometres, so AOS/LOS "
                        "may be out by a minute or more. Refresh before planning.")
    if a >= EPOCH_AGE_WARN_DAYS:
        return EpochAge(days, "aging",
                        f"element set is {a:.1f} days old ({direction} epoch): "
                        "expect pass times good to a few seconds, not sub-second.")
    return EpochAge(days, "fresh",
                    f"element set is {a:.2f} days old ({direction} epoch).")


class SGP4Propagator:
    """Propagate one element set. TLE and OMM take the same path in here.

    Both formats are reduced to :class:`MeanElements` at ingest and initialised
    through ``sgp4init``, rather than one going through ``twoline2rv`` and the
    other through ``omm.initialize``. That means there is exactly one place
    where units are converted, and the TLE/OMM equivalence test in the ingest
    suite is the only thing that has to hold for the two to agree.
    """

    def __init__(self, elements: MeanElements, *,
                 gravity: str = "wgs72", opsmode: str = "i",
                 warn_on_stale: bool = True):
        if gravity not in GRAVITY_MODELS:
            raise ValueError(f"gravity must be one of {sorted(GRAVITY_MODELS)}")
        if opsmode not in ("i", "a"):
            raise ValueError("opsmode must be 'i' (improved) or 'a' (AFSPC legacy)")

        self.elements = elements
        self.gravity = gravity
        self.opsmode = opsmode
        self.warn_on_stale = warn_on_stale

        # sgp4init wants days since 1949 December 31 00:00 UT, and the deep-space
        # initialisation is genuinely sensitive to the last bits of it: the
        # lunar-solar secular terms are seeded from this number, and a 2e-11 day
        # difference shows up as ~1e-7 km after the three-and-a-half-year
        # propagation in Vallado's verification set.
        #
        # So reproduce the reference's arithmetic exactly, summing the Julian
        # date before subtracting the origin. Splitting the subtraction is
        # numerically *better* and gives a different answer -- but "better" is
        # not the goal here; agreeing with the implementation the element sets
        # and the published test vectors were made with is.
        if elements.epoch_jd is not None:
            epoch_days = ((elements.epoch_jd + (elements.epoch_jd_fraction or 0.0))
                          - _SGP4_EPOCH_JD)
        else:
            epoch_days = (elements.epoch - _SGP4_EPOCH).total_seconds() / 86400.0

        satrec = Satrec()
        satrec.sgp4init(
            GRAVITY_MODELS[gravity],
            opsmode,
            elements.norad_id,
            epoch_days,
            elements.bstar,
            elements.mean_motion_dot,
            elements.mean_motion_ddot,
            elements.eccentricity,
            elements.arg_perigee,
            elements.inclination,
            elements.mean_anomaly,
            elements.mean_motion,
            elements.raan,
        )
        if elements.epoch_jd is not None:
            # Keep the split form too, so tsince arithmetic starts from the
            # same numbers the reference twoline2rv path would have used.
            satrec.jdsatepoch = elements.epoch_jd
            satrec.jdsatepochF = elements.epoch_jd_fraction or 0.0
        self._satrec = satrec

    # --- introspection ---------------------------------------------------

    @property
    def norad_id(self) -> int:
        return self.elements.norad_id

    @property
    def name(self) -> str:
        return self.elements.name or f"NORAD {self.elements.norad_id}"

    @property
    def is_deep_space(self) -> bool:
        """True when SGP4 hands off to the SDP4 branch (period >= 225 minutes).

        Worth surfacing: the deep-space branch is where the resonance and
        lunar-solar terms live, and it is the half of SGP4 that hand
        reimplementations get wrong.
        """
        return self._satrec.method == "d"

    @property
    def perigee_altitude_km(self) -> float:
        """Perigee height above the SGP4 gravity model's spherical Earth."""
        return self._satrec.altp * self._satrec.radiusearthkm

    @property
    def apogee_altitude_km(self) -> float:
        return self._satrec.alta * self._satrec.radiusearthkm

    def epoch_age(self, when: datetime) -> EpochAge:
        return describe_epoch_age(self.elements.epoch_age_days(when))

    # --- propagation -----------------------------------------------------

    def at(self, when: datetime) -> TEMEState:
        """State at a single time. Returned in TEME, tagged as such."""
        return self.at_many([when])

    def at_many(self, times: Sequence[datetime]) -> TEMEState:
        """Vectorised propagation. This is the fast path; ``at`` calls it."""
        times = list(times)
        if not times:
            raise ValueError("no times given")
        jd, fr = julian_date(times)
        jd = np.atleast_1d(np.asarray(jd, dtype=float))
        fr = np.atleast_1d(np.asarray(fr, dtype=float))

        errors, r, v = self._satrec.sgp4_array(jd, fr)
        bad = np.nonzero(errors)[0]
        if bad.size:
            i = int(bad[0])
            raise PropagationError(int(errors[i]), times[i], self.norad_id)

        ages = np.array([self.elements.epoch_age_days(t) for t in times])
        if self.warn_on_stale:
            worst = float(np.max(np.abs(ages)))
            if worst >= EPOCH_AGE_WARN_DAYS:
                warnings.warn(str(describe_epoch_age(
                    ages[int(np.argmax(np.abs(ages)))])),
                    StaleElementsWarning, stacklevel=2)

        return TEMEState(times=tuple(times), position_km=r,
                         velocity_km_s=v, epoch_age_days=ages)

    def at_tsince(self, minutes: Sequence[float] | float) -> TEMEState:
        """Propagate by minutes from the element epoch.

        This is SGP4's own native interface. It exists here mainly because
        Vallado's verification cases are specified in minutes-since-epoch, and
        going through it avoids rounding the epoch to ``datetime``'s microsecond
        resolution before adding the offset.
        """
        ts = np.atleast_1d(np.asarray(minutes, dtype=float))
        # Keep the whole days out of the fraction: one of Vallado's cases runs
        # 3.5 years past epoch, and folding 1280 days into ``fr`` costs enough
        # precision to break the published tolerance.
        whole, fraction = np.divmod(ts / 1440.0, 1.0)
        errors, r, v = self._satrec.sgp4_array(
            self._satrec.jdsatepoch + whole,
            self._satrec.jdsatepochF + fraction)
        times = tuple(self.elements.epoch + timedelta(minutes=float(t)) for t in ts)
        bad = np.nonzero(errors)[0]
        if bad.size:
            i = int(bad[0])
            raise PropagationError(int(errors[i]), times[i], self.norad_id)
        return TEMEState(times=times, position_km=r, velocity_km_s=v,
                         epoch_age_days=ts / 1440.0)

    def over(self, start: datetime, stop: datetime,
             step: timedelta) -> TEMEState:
        """Propagate on a regular grid over ``[start, stop]`` inclusive."""
        if step.total_seconds() <= 0:
            raise ValueError("step must be positive")
        if stop < start:
            raise ValueError("stop is before start")
        n = int((stop - start) / step) + 1
        return self.at_many([start + i * step for i in range(n)])

    def __repr__(self) -> str:
        branch = "SDP4 (deep space)" if self.is_deep_space else "SGP4 (near Earth)"
        return (f"SGP4Propagator({self.name!r}, epoch="
                f"{self.elements.epoch.isoformat()}, {branch})")


def propagator_from_tle(line1: str, line2: str, name: str | None = None,
                        **kw) -> SGP4Propagator:
    """Convenience: parse a TLE and return a propagator for it."""
    from ..ingest.tle import parse_tle
    return SGP4Propagator(parse_tle(line1, line2, name), **kw)
