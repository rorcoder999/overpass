"""Radio horizon between two arbitrary altitudes.

    d_km = 3.57 (sqrt(h1_m) + sqrt(h2_m))

That constant is ``sqrt(2 R_earth)`` with the units folded in, and it is the
**geometric** horizon: the distance at which a straight line from one point
grazes the Earth and reaches the other. It is widely quoted with a claim that
it includes atmospheric refraction. It does not. The refracted version uses an
effective Earth radius of 4/3 the real one, which pulls the constant out to
4.12 and buys about 15% more range::

    geometric   d_km = 3.57 (sqrt(h1) + sqrt(h2))
    refracted   d_km = 4.12 (sqrt(h1) + sqrt(h2))     (k = 4/3)

Both are here, geometric by default, because a chase plan built on the
optimistic number is a chase plan that loses the signal early.

The number people find surprising: from 30 km, the geometric horizon is 618 km
*to a point at sea level*, and 725 km to a chase car on a 900 m plateau. A
balloon payload is in line of sight of most of a small country. That is why
balloon telemetry works at all on 100 mW, and why the chase car's problem is
almost never range -- it is the last few hundred metres after landing, when the
payload is on the ground behind a hill and the horizon formula says nothing
useful at all.

For anything precise, do not use these formulae: the look-angle engine already
computes the exact elevation angle through the WGS84 ellipsoid, and elevation
above zero *is* line of sight. These are the pocket versions, for planning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: sqrt(2 R) with R = 6371 km, giving km per sqrt(metre).
GEOMETRIC_COEFFICIENT = 3.5696
#: The same with an effective Earth radius of 4/3 R, the standard refraction
#: assumption for VHF and above in a normally-stratified atmosphere.
REFRACTED_COEFFICIENT = 4.1218

EARTH_RADIUS_M = 6371008.8


def horizon_distance_km(altitude_m, *, k_factor: float = 1.0) -> float:
    """Distance from a point at ``altitude_m`` to its own horizon.

    ``k_factor`` is the effective-Earth-radius multiplier: 1.0 for geometric,
    4/3 for standard refraction, and lower than 1 for the sub-refractive
    conditions that occasionally appear over hot ground.
    """
    h = np.asarray(altitude_m, dtype=float)
    if np.any(h < 0.0):
        raise ValueError("altitude must be non-negative")
    return GEOMETRIC_COEFFICIENT * math.sqrt(k_factor) * np.sqrt(h)


def radio_horizon_km(altitude_1_m, altitude_2_m, *,
                     k_factor: float = 1.0) -> float:
    """Maximum line-of-sight range between two altitudes.

    Each end contributes its own horizon distance and they meet in the middle,
    which is why the formula is a sum of square roots rather than anything more
    interesting.
    """
    return (horizon_distance_km(altitude_1_m, k_factor=k_factor)
            + horizon_distance_km(altitude_2_m, k_factor=k_factor))


def altitude_for_range_km(range_km: float, other_altitude_m: float = 0.0, *,
                          k_factor: float = 1.0) -> float:
    """How high one end must be to see the other at this range.

    The inverse question, and the one a launch plan actually asks: "the chase
    car will be 200 km away at burst -- can it still hear the payload?"
    """
    reach = horizon_distance_km(other_altitude_m, k_factor=k_factor)
    remaining = range_km - float(reach)
    if remaining <= 0.0:
        return 0.0
    return (remaining / (GEOMETRIC_COEFFICIENT * math.sqrt(k_factor))) ** 2


@dataclass(frozen=True)
class HorizonComparison:
    """The pocket formula against the exact geometry, so the error is visible."""

    range_km: float
    geometric_horizon_km: float
    refracted_horizon_km: float
    exact_elevation_deg: float

    @property
    def in_sight_geometric(self) -> bool:
        return self.range_km <= self.geometric_horizon_km

    @property
    def in_sight_exact(self) -> bool:
        return self.exact_elevation_deg >= 0.0

    @property
    def agrees(self) -> bool:
        return self.in_sight_geometric == self.in_sight_exact

    def __str__(self) -> str:
        return (f"range {self.range_km:.1f} km, geometric horizon "
                f"{self.geometric_horizon_km:.1f} km (refracted "
                f"{self.refracted_horizon_km:.1f}), exact elevation "
                f"{self.exact_elevation_deg:+.2f} deg -> "
                f"{'in sight' if self.in_sight_exact else 'below the horizon'}")


def compare_with_exact(station, trajectory, when) -> HorizonComparison:
    """Check the rule of thumb against the ellipsoid, at one instant.

    The exact answer is already available -- elevation above zero is line of
    sight, computed through WGS84 by the same code the satellite path uses --
    so this exists to show how good the approximation is rather than to replace
    it. On a balloon flight the two agree to within a kilometre or two of range.
    """
    from ..observe.lookangles import look_angles

    angles = look_angles(trajectory.at(when), station)
    altitude_m = trajectory.altitude_m(when)
    return HorizonComparison(
        range_km=float(angles.range_km[0]),
        geometric_horizon_km=float(radio_horizon_km(station.altitude_m,
                                                    altitude_m)),
        refracted_horizon_km=float(radio_horizon_km(station.altitude_m,
                                                    altitude_m, k_factor=4 / 3)),
        exact_elevation_deg=float(angles.elevation_deg[0]))
