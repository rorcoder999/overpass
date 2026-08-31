"""Sunlight: is the satellite lit, and is the observer in the dark?

This is what turns "the ISS passes over at 19:42" into "you can actually see
it." An optical pass needs two things at once: the satellite in sunlight, and
the observer's sky dark enough for it to stand out.

Two modelling choices worth stating.

**A conical shadow, not a cylinder.** The cylindrical approximation treats the
Sun as a point source and the Earth's shadow as a tube of constant radius. It
is easy and it is wrong at the edges: the real umbra is a cone that closes to a
point about 1.4 million km behind the Earth, and it is surrounded by a penumbra
where the Sun is partly occulted. For LEO the umbra is only about 2% narrower
than the cylinder, but the *penumbra* is where the interesting behaviour is --
a satellite entering shadow fades over tens of seconds rather than switching
off, and near the terminator a pass can be entirely penumbral. Modelling both
cones costs a dozen lines.

**Selectable twilight.** Civil (-6 degrees), nautical (-12), astronomical
(-18). Which one is right depends on the target and the site: the ISS at
magnitude -3 is obvious in civil twilight from a city, while a magnitude 6
cubesat needs an astronomically dark sky and a rural horizon. Hard-coding one
of them would quietly decide that for the user.

The solar position is the low-precision analytic series from the *Astronomical
Almanac*, good to about 0.01 degrees. That is three orders of magnitude better
than needed here: the Sun is half a degree wide, twilight thresholds are
conventions rather than measurements, and shadow entry timing to a second needs
far less accuracy than shadow *geometry* suggests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Sequence

import numpy as np

from ..propagate.frames import (
    DEFAULT_EOP,
    EOP,
    ITRFState,
    TEMEState,
    julian_date,
    teme_to_itrf,
)
from .station import Station

#: Astronomical unit, km.
AU_KM = 149597870.7
#: Solar radius, km.
SUN_RADIUS_KM = 696000.0
#: Earth mean radius used for the shadow cones, km. The shadow is a
#: whole-Earth effect, so the mean radius is the right choice here even though
#: everything else in this package uses the ellipsoid.
EARTH_RADIUS_KM = 6378.137

J2000_JD = 2451545.0


class Twilight(float, Enum):
    """Solar elevation below which the observer's sky counts as dark."""

    SUNSET = math.radians(-0.833)      # refracted upper limb on the horizon
    CIVIL = math.radians(-6.0)
    NAUTICAL = math.radians(-12.0)
    ASTRONOMICAL = math.radians(-18.0)


class Shadow(str, Enum):
    SUNLIT = "sunlit"
    PENUMBRA = "penumbra"
    UMBRA = "umbra"


def sun_position_teme(times: Sequence[datetime]) -> np.ndarray:
    """Geocentric solar position in km, shape ``(N, 3)``.

    The *Astronomical Almanac*'s low-precision formulae, which produce the mean
    equator and equinox of date. That is not exactly TEME -- TEME uses the
    true equator -- but the two differ by the nutation terms, at most about 17
    arcseconds. Seventeen arcseconds moves the shadow terminator by well under
    a kilometre at LEO and moves a twilight threshold by 0.005 degrees, both far
    below the honesty of the model as a whole. Naming the frame TEME here is a
    deliberate, bounded approximation rather than an oversight.
    """
    jd, fr = julian_date(list(times))
    n = (np.atleast_1d(np.asarray(jd, dtype=float)) - J2000_JD
         + np.atleast_1d(np.asarray(fr, dtype=float)))

    mean_longitude = np.deg2rad((280.460 + 0.9856474 * n) % 360.0)
    mean_anomaly = np.deg2rad((357.528 + 0.9856003 * n) % 360.0)
    ecliptic_longitude = (mean_longitude
                          + np.deg2rad(1.915) * np.sin(mean_anomaly)
                          + np.deg2rad(0.020) * np.sin(2.0 * mean_anomaly))
    obliquity = np.deg2rad(23.439 - 0.0000004 * n)
    distance = (1.00014
                - 0.01671 * np.cos(mean_anomaly)
                - 0.00014 * np.cos(2.0 * mean_anomaly)) * AU_KM

    return np.stack([
        distance * np.cos(ecliptic_longitude),
        distance * np.cos(obliquity) * np.sin(ecliptic_longitude),
        distance * np.sin(obliquity) * np.sin(ecliptic_longitude),
    ], axis=1)


def shadow_state(satellite_km: np.ndarray, sun_km: np.ndarray) -> np.ndarray:
    """Classify each sample as sunlit, penumbral or umbral.

    Vallado's dual-cone shadow test. Both vectors must be geocentric and in the
    same frame; which frame does not matter, only that they agree.

    The two half-angles come from similar triangles on the Sun-Earth pair::

        alpha_umb = asin((R_sun - R_earth) / d_sun)   ~ 0.264 degrees
        alpha_pen = asin((R_sun + R_earth) / d_sun)   ~ 0.269 degrees

    A satellite on the far side of the Earth from the Sun is inside a cone if
    its perpendicular distance from the shadow axis is less than the cone's
    radius at its distance along that axis.
    """
    r_sat = np.atleast_2d(np.asarray(satellite_km, dtype=float))
    r_sun = np.atleast_2d(np.asarray(sun_km, dtype=float))
    if r_sat.shape != r_sun.shape:
        raise ValueError("satellite and Sun arrays must have the same shape")

    d_sun = np.linalg.norm(r_sun, axis=1)
    sat_range = np.linalg.norm(r_sat, axis=1)
    sun_hat = r_sun / d_sun[:, None]

    alpha_umb = np.arcsin((SUN_RADIUS_KM - EARTH_RADIUS_KM) / d_sun)
    alpha_pen = np.arcsin((SUN_RADIUS_KM + EARTH_RADIUS_KM) / d_sun)

    # Component of the satellite position along the anti-Sun direction, and
    # perpendicular to it.
    along = -np.einsum("ij,ij->i", r_sat, sun_hat)
    perpendicular = np.sqrt(np.maximum(sat_range ** 2 - along ** 2, 0.0))

    result = np.full(r_sat.shape[0], Shadow.SUNLIT.value, dtype=object)
    behind = along > 0.0

    # Penumbra cone diverges away from the Earth; umbra cone converges.
    pen_radius = np.tan(alpha_pen) * (EARTH_RADIUS_KM / np.sin(alpha_pen) + along)
    umb_radius = np.tan(alpha_umb) * (EARTH_RADIUS_KM / np.sin(alpha_umb) - along)

    in_penumbra = behind & (perpendicular <= pen_radius)
    in_umbra = in_penumbra & (perpendicular <= umb_radius)
    result[in_penumbra] = Shadow.PENUMBRA.value
    result[in_umbra] = Shadow.UMBRA.value
    return result


def solar_elevation(station: Station, times: Sequence[datetime], *,
                    eop: EOP = DEFAULT_EOP) -> np.ndarray:
    """Solar elevation at the station, radians. Negative after sunset."""
    times = list(times)
    sun_teme = sun_position_teme(times)
    sun_state = TEMEState(times=tuple(times), position_km=sun_teme,
                          velocity_km_s=np.zeros_like(sun_teme),
                          epoch_age_days=np.zeros(len(times)))
    sun_itrf = teme_to_itrf(sun_state, eop)

    relative = sun_itrf.position_km - station.ecef_km
    zenith = station.sez_matrix[2] @ relative.T
    return np.arcsin(np.clip(zenith / np.linalg.norm(relative, axis=1), -1.0, 1.0))


@dataclass(frozen=True)
class Illumination:
    """Whether each sample is optically observable, and why or why not."""

    times: tuple[datetime, ...]
    shadow: np.ndarray               # Shadow values
    solar_elevation: np.ndarray      # rad, at the station
    twilight: Twilight

    @property
    def satellite_sunlit(self) -> np.ndarray:
        """Fully lit. Penumbral samples are excluded: the satellite is fading."""
        return self.shadow == Shadow.SUNLIT.value

    @property
    def satellite_partly_lit(self) -> np.ndarray:
        return self.shadow != Shadow.UMBRA.value

    @property
    def observer_dark(self) -> np.ndarray:
        return self.solar_elevation < float(self.twilight)

    @property
    def optically_visible(self) -> np.ndarray:
        """The conjunction that matters: lit satellite, dark observer."""
        return self.satellite_sunlit & self.observer_dark

    @property
    def solar_elevation_deg(self) -> np.ndarray:
        return np.rad2deg(self.solar_elevation)

    def summary(self) -> str:
        if np.any(self.optically_visible):
            fraction = float(np.mean(self.optically_visible))
            return f"optically visible ({fraction * 100:.0f}% of the window)"
        if not np.any(self.observer_dark):
            worst = float(np.min(self.solar_elevation_deg))
            return f"daylight at the station (Sun no lower than {worst:+.1f} deg)"
        if not np.any(self.satellite_partly_lit):
            return "satellite in the Earth's shadow throughout"
        if np.any(self.shadow == Shadow.PENUMBRA.value):
            return "satellite penumbral only -- fading, likely too faint"
        return "not optically visible"


def illumination(state: TEMEState | ITRFState, station: Station, *,
                 twilight: Twilight = Twilight.CIVIL,
                 eop: EOP = DEFAULT_EOP) -> Illumination:
    """Shadow state and observer darkness for every sample in ``state``."""
    if isinstance(state, ITRFState):
        # Compare like with like: put the Sun in ITRF too.
        sun = teme_to_itrf(
            TEMEState(times=state.times,
                      position_km=sun_position_teme(list(state.times)),
                      velocity_km_s=np.zeros((len(state), 3)),
                      epoch_age_days=np.zeros(len(state))), eop).position_km
    elif isinstance(state, TEMEState):
        sun = sun_position_teme(list(state.times))
    else:
        raise TypeError(
            f"illumination needs a TEME or ITRF state, got {type(state).__name__}")

    return Illumination(times=state.times,
                        shadow=shadow_state(state.position_km, sun),
                        solar_elevation=solar_elevation(station, list(state.times),
                                                        eop=eop),
                        twilight=twilight)
