"""EDUCATIONAL J2 secular propagator. Not used for any answer this tool reports.

The Earth's equatorial bulge is by far the largest departure from a point mass:
J2 is about 1.08e-3, roughly a thousand times any other zonal harmonic. Its
first-order secular effect on a Keplerian orbit is closed-form, which makes it
the most physically illuminating thing you can add to a two-body propagator for
an afternoon's work. Three angles drift and nothing else does::

    dRAAN/dt  = -3/2  J2 (Re/p)^2 n  cos i
    dargp/dt  =  3/4  J2 (Re/p)^2 n  (5 cos^2 i - 1)
    dM/dt     =  n + 3/4 J2 (Re/p)^2 n sqrt(1-e^2) (3 cos^2 i - 1)

with ``p = a(1 - e^2)`` the semi-latus rectum.

Three things fall straight out of those expressions and are worth being able to
say out loud:

* **Nodal regression.** For a 51.6-degree, 400 km orbit the node moves about
  -5 degrees per day. That is why an ISS pass is roughly 23 minutes earlier
  each day, and it is the single biggest reason a two-body propagator's ground
  track walks away from reality within hours.
* **Sun-synchronous orbits.** Set dRAAN/dt to +0.9856 degrees/day (one year of
  right ascension) and solve for i: near 98 degrees for a low orbit. The
  retrograde inclination is not a choice, it is what makes cos i negative.
* **The critical inclination.** ``5 cos^2 i - 1 = 0`` gives i = 63.4 degrees,
  where perigee stops rotating. Molniya orbits sit exactly there so that apogee
  stays over the northern hemisphere.

Still missing relative to SGP4: drag (so no decay), all other harmonics, third
bodies, radiation pressure, and every short-period term.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

import numpy as np

from ..ingest.elements import MeanElements
from .frames import TEMEState
from .kepler import MU_WGS72, RE_WGS72, semi_major_axis, state_from_elements

#: WGS72 second zonal harmonic, the value SGP4 itself uses.
J2_WGS72 = 1.082616e-3

#: Where 5 cos^2 i - 1 = 0 and apsidal rotation vanishes, in radians.
CRITICAL_INCLINATION = math.acos(math.sqrt(1.0 / 5.0))

#: Mean rate the Sun's right ascension advances, rad/s -- what a sun-synchronous
#: orbit's node must match.
SUN_SYNC_NODE_RATE = 2.0 * math.pi / (365.2421897 * 86400.0)


@dataclass(frozen=True)
class SecularRates:
    """First-order J2 secular drift rates, rad/s."""

    raan_dot: float
    arg_perigee_dot: float
    mean_anomaly_dot: float

    @property
    def raan_deg_per_day(self) -> float:
        return math.degrees(self.raan_dot) * 86400.0

    @property
    def arg_perigee_deg_per_day(self) -> float:
        return math.degrees(self.arg_perigee_dot) * 86400.0


def secular_rates(a_km: float, eccentricity: float, inclination: float, *,
                  mu: float = MU_WGS72, re_km: float = RE_WGS72,
                  j2: float = J2_WGS72) -> SecularRates:
    """The three closed-form drift rates. This is the whole physics content."""
    n = math.sqrt(mu / a_km ** 3)                     # rad/s
    p = a_km * (1.0 - eccentricity ** 2)
    factor = 1.5 * j2 * (re_km / p) ** 2 * n
    cos_i = math.cos(inclination)
    return SecularRates(
        raan_dot=-factor * cos_i,
        arg_perigee_dot=0.5 * factor * (5.0 * cos_i ** 2 - 1.0),
        mean_anomaly_dot=n + 0.5 * factor * math.sqrt(1.0 - eccentricity ** 2)
        * (3.0 * cos_i ** 2 - 1.0),
    )


def sun_synchronous_inclination(a_km: float, eccentricity: float = 0.0, *,
                                mu: float = MU_WGS72, re_km: float = RE_WGS72,
                                j2: float = J2_WGS72) -> float:
    """Inclination whose nodal regression matches the Sun's motion, radians.

    Invert the RAAN rate expression. Always retrograde, because the required
    node rate is positive and ``-cos i`` must therefore be positive.
    """
    n = math.sqrt(mu / a_km ** 3)
    p = a_km * (1.0 - eccentricity ** 2)
    cos_i = -SUN_SYNC_NODE_RATE / (1.5 * j2 * (re_km / p) ** 2 * n)
    if not -1.0 <= cos_i <= 1.0:
        raise ValueError(
            f"no sun-synchronous inclination exists at a = {a_km:.1f} km "
            "(the required node rate exceeds what J2 can supply)")
    return math.acos(cos_i)


class J2SecularPropagator:
    """Two-body motion plus first-order J2 secular drift. Educational.

    Same caveats as :class:`~overpass.propagate.kepler.TwoBodyPropagator`: the
    element set's mean elements are used as if they were osculating, and there
    is no drag. What this adds is the dominant *shape* of the real motion --
    the node and perigee moving -- which is why its ground track stays sensible
    for days where the two-body one does not.
    """

    def __init__(self, elements: MeanElements, *, mu: float = MU_WGS72,
                 re_km: float = RE_WGS72, j2: float = J2_WGS72):
        self.elements = elements
        self.mu = mu
        self.a_km = semi_major_axis(elements.mean_motion, mu)
        self.rates = secular_rates(self.a_km, elements.eccentricity,
                                   elements.inclination, mu=mu, re_km=re_km, j2=j2)

    def at_many(self, times: Sequence[datetime]) -> TEMEState:
        times = list(times)
        dt = np.array([(t - self.elements.epoch).total_seconds() for t in times])
        raan = self.elements.raan + self.rates.raan_dot * dt
        argp = self.elements.arg_perigee + self.rates.arg_perigee_dot * dt
        mean_anomaly = self.elements.mean_anomaly + self.rates.mean_anomaly_dot * dt

        # RAAN varies per sample, so rotate one sample at a time rather than
        # pretending it is constant; the whole point of this module is that it
        # is not.
        r = np.empty((len(times), 3))
        v = np.empty((len(times), 3))
        for i in range(len(times)):
            ri, vi = state_from_elements(
                self.a_km, self.elements.eccentricity, self.elements.inclination,
                float(raan[i]), np.array([argp[i]]), np.array([mean_anomaly[i]]),
                self.mu)
            r[i], v[i] = ri[0], vi[0]

        return TEMEState(times=tuple(times), position_km=r, velocity_km_s=v,
                         epoch_age_days=dt / 86400.0)

    def at(self, when: datetime) -> TEMEState:
        return self.at_many([when])

    def __repr__(self) -> str:
        return (f"J2SecularPropagator({self.elements.name or self.elements.norad_id!r}, "
                f"node {self.rates.raan_deg_per_day:+.3f} deg/day, "
                f"perigee {self.rates.arg_perigee_deg_per_day:+.3f} deg/day) "
                "[educational]")
