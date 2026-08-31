"""Predicted ascent, burst and descent, with wind drift.

Enough to plan a launch and a chase, and explicit about what it is not: a real
flight prediction needs a gridded wind forecast (NOAA GFS, which is what
CUSF's predictor and habhub use) interpolated in three dimensions and in time.
This module takes a layered wind profile the user supplies -- from a forecast
sounding, from last year's flight, or from a guess -- and is honest that the
landing point is only as good as that input.

What it does model properly:

* **Ascent** at a roughly constant rate, which is what constant free lift
  gives: buoyancy and drag both scale with ambient density, so the rate barely
  changes with altitude. This surprises people who expect it to slow down.
* **Burst** where the envelope reaches its rated diameter, computed from the
  ISA density profile rather than assumed.
* **Descent** under a parachute, which is *not* constant: it goes as
  ``1/sqrt(rho)``, so the payload leaves 30 km at 40 m/s and lands at 5. The
  descent takes about a third of the time the ascent did, which is the single
  most useful thing for a chase team to internalise.
* **Drift**, integrated layer by layer through whatever wind profile it is
  given. The balloon is a passive tracer: it goes exactly where the air goes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Sequence

import numpy as np

from ..propagate.frames import WGS84_A_KM
from .atmosphere import (
    RHO0,
    burst_altitude_m,
    density_kg_m3,
    parachute_area_for_landing_speed,
    terminal_velocity_m_s,
)
from .trajectory import BalloonTrajectory, Fix


@dataclass(frozen=True)
class WindLayer:
    """Wind at one altitude. ``bearing`` is the direction the wind blows *to*.

    Meteorological convention names the direction wind comes *from*; aviation
    and drift calculations want where it is going. Getting this backwards puts
    the landing site the same distance on the wrong side of the launch point,
    which is a memorable way to lose a payload, so the field is named for what
    it means.
    """

    altitude_m: float
    speed_m_s: float
    bearing_to_rad: float

    @classmethod
    def from_meteorological(cls, altitude_m: float, speed_m_s: float,
                            from_bearing_deg: float) -> "WindLayer":
        """Build from the convention a forecast sounding actually uses."""
        return cls(altitude_m, speed_m_s,
                   math.radians((from_bearing_deg + 180.0) % 360.0))


@dataclass(frozen=True)
class WindProfile:
    """Layered wind, linearly interpolated in altitude.

    A stand-in for a real forecast. The two features that matter for a mid-
    latitude flight are both representable: strong low-level flow in the first
    few kilometres, and the stratospheric reversal above about 20 km which is
    why summer flights often land close to where they launched.
    """

    layers: tuple[WindLayer, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "layers",
                           tuple(sorted(self.layers, key=lambda l: l.altitude_m)))

    @classmethod
    def calm(cls) -> "WindProfile":
        return cls(())

    @classmethod
    def uniform(cls, speed_m_s: float, bearing_to_deg: float) -> "WindProfile":
        return cls((WindLayer(0.0, speed_m_s, math.radians(bearing_to_deg)),))

    def velocity_ms(self, altitude_m: float) -> tuple[float, float]:
        """(east, north) wind components in m/s at this altitude."""
        if not self.layers:
            return 0.0, 0.0
        heights = np.array([l.altitude_m for l in self.layers])
        # Interpolate the components, not speed and bearing: interpolating a
        # bearing across the 0/360 wrap gives a wind blowing the wrong way.
        east = np.array([l.speed_m_s * math.sin(l.bearing_to_rad)
                         for l in self.layers])
        north = np.array([l.speed_m_s * math.cos(l.bearing_to_rad)
                          for l in self.layers])
        return (float(np.interp(altitude_m, heights, east)),
                float(np.interp(altitude_m, heights, north)))


@dataclass(frozen=True)
class FlightProfile:
    """The launch parameters that determine a flight.

    Defaults are a small, ordinary latex sounding flight: a 600 g balloon
    launched at 1.7 m diameter with about 2 kg of payload and enough free lift
    for 5 m/s of ascent.
    """

    launch_diameter_m: float = 1.7
    burst_diameter_m: float = 7.0
    ascent_rate_m_s: float = 5.0
    payload_mass_kg: float = 2.0
    #: Parachute canopy area. None sizes it for ``landing_speed_m_s``.
    parachute_area_m2: float | None = None
    landing_speed_m_s: float = 5.0
    drag_coefficient: float = 1.5
    #: Some flights float instead of bursting; a cap keeps the model finite.
    float_altitude_m: float | None = None

    @property
    def burst_altitude_m(self) -> float:
        if self.float_altitude_m is not None:
            return self.float_altitude_m
        return burst_altitude_m(self.launch_diameter_m, self.burst_diameter_m)

    @property
    def canopy_area_m2(self) -> float:
        if self.parachute_area_m2 is not None:
            return self.parachute_area_m2
        return parachute_area_for_landing_speed(
            self.payload_mass_kg, self.landing_speed_m_s,
            drag_coefficient=self.drag_coefficient)

    def descent_rate_m_s(self, altitude_m):
        return terminal_velocity_m_s(self.payload_mass_kg, self.canopy_area_m2,
                                     altitude_m,
                                     drag_coefficient=self.drag_coefficient)

    def summary(self) -> str:
        return (f"{self.launch_diameter_m:.1f} m balloon bursting at "
                f"{self.burst_diameter_m:.1f} m -> {self.burst_altitude_m / 1000:.1f} km; "
                f"ascent {self.ascent_rate_m_s:.1f} m/s; "
                f"{self.payload_mass_kg:.1f} kg on {self.canopy_area_m2:.2f} m2 "
                f"of canopy -> {self.landing_speed_m_s:.1f} m/s landing")


def predict(profile: FlightProfile, launch_time: datetime,
            launch_latitude_deg: float, launch_longitude_deg: float, *,
            launch_altitude_m: float = 0.0,
            wind: WindProfile | None = None,
            step_seconds: float = 10.0,
            name: str = "balloon") -> BalloonTrajectory:
    """Integrate a flight forward from launch to landing.

    Forward Euler on a 10 second step. That is crude and entirely adequate:
    the dominant error is the wind forecast, which is wrong by tens of percent,
    and no integrator fixes that. Halving the step changes the landing point by
    metres and the forecast changes it by kilometres.
    """
    if launch_time.tzinfo is None:
        raise ValueError("naive datetime; launch_time must be timezone-aware UTC")
    wind = wind or WindProfile.calm()

    latitude = math.radians(launch_latitude_deg)
    longitude = math.radians(launch_longitude_deg)
    altitude = float(launch_altitude_m)
    burst = profile.burst_altitude_m
    if burst <= altitude:
        raise ValueError(
            f"burst altitude {burst:.0f} m is at or below the launch site")

    fixes = [Fix(launch_time, latitude, longitude, altitude)]
    time = launch_time
    ascending = True
    # A flight that somehow never lands must still terminate.
    max_steps = int(12 * 3600 / step_seconds)

    for _ in range(max_steps):
        vertical = (profile.ascent_rate_m_s if ascending
                    else -float(profile.descent_rate_m_s(altitude)))
        east, north = wind.velocity_ms(altitude)

        # Metres of ground distance to radians, on a sphere of the local
        # radius. At balloon altitudes the difference from the ellipsoid is
        # under a metre over a whole flight.
        radius_m = (WGS84_A_KM * 1000.0) + altitude
        latitude += (north * step_seconds) / radius_m
        longitude += ((east * step_seconds)
                      / (radius_m * max(math.cos(latitude), 1e-6)))
        altitude += vertical * step_seconds
        time += timedelta(seconds=step_seconds)

        if ascending and altitude >= burst:
            altitude = burst
            ascending = False
            # Record burst as its own fix so the velocity discontinuity lands
            # exactly on a knot rather than being smeared across an interval.
            fixes.append(Fix(time, latitude, longitude, altitude))
            continue

        if altitude <= launch_altitude_m and not ascending:
            altitude = launch_altitude_m
            fixes.append(Fix(time, latitude, longitude, altitude))
            break

        fixes.append(Fix(time, latitude, longitude, altitude))
    else:
        raise RuntimeError(
            "flight did not land within 12 hours; check the descent rate or "
            "set float_altitude_m if this is meant to be a floater")

    return BalloonTrajectory(name, fixes, predicted=True)


@dataclass(frozen=True)
class FlightSummary:
    """The numbers a launch briefing needs."""

    launch_time: datetime
    burst_time: datetime
    landing_time: datetime
    burst_altitude_m: float
    landing_latitude_deg: float
    landing_longitude_deg: float
    range_km: float
    bearing_deg: float

    @property
    def ascent_duration(self) -> timedelta:
        return self.burst_time - self.launch_time

    @property
    def descent_duration(self) -> timedelta:
        return self.landing_time - self.burst_time

    def __str__(self) -> str:
        return (
            f"launch {self.launch_time.strftime('%H:%M:%S')} -> "
            f"burst {self.burst_time.strftime('%H:%M:%S')} at "
            f"{self.burst_altitude_m / 1000:.1f} km -> "
            f"landing {self.landing_time.strftime('%H:%M:%S')}\n"
            f"  ascent {self.ascent_duration.total_seconds() / 60:.0f} min, "
            f"descent {self.descent_duration.total_seconds() / 60:.0f} min "
            f"({self.descent_duration / self.ascent_duration * 100:.0f}% of the "
            "ascent -- descent is much faster at the top)\n"
            f"  landing {self.landing_latitude_deg:.4f}, "
            f"{self.landing_longitude_deg:.4f}: "
            f"{self.range_km:.1f} km on a bearing of {self.bearing_deg:.0f} deg")


def summarise(trajectory: BalloonTrajectory) -> FlightSummary:
    """Reduce a trajectory to the launch-briefing numbers."""
    apogee_time, apogee_m = trajectory.apogee
    launch, landing = trajectory.fixes[0], trajectory.fixes[-1]

    # Great-circle range and initial bearing from launch to landing.
    d_lon = landing.longitude - launch.longitude
    sin_lat1, cos_lat1 = math.sin(launch.latitude), math.cos(launch.latitude)
    sin_lat2, cos_lat2 = math.sin(landing.latitude), math.cos(landing.latitude)
    central = math.acos(max(-1.0, min(1.0,
                                      sin_lat1 * sin_lat2
                                      + cos_lat1 * cos_lat2 * math.cos(d_lon))))
    bearing = math.atan2(math.sin(d_lon) * cos_lat2,
                         cos_lat1 * sin_lat2 - sin_lat1 * cos_lat2 * math.cos(d_lon))

    return FlightSummary(
        launch_time=launch.time,
        burst_time=apogee_time,
        landing_time=landing.time,
        burst_altitude_m=apogee_m,
        landing_latitude_deg=landing.latitude_deg,
        landing_longitude_deg=landing.longitude_deg,
        range_km=central * WGS84_A_KM,
        bearing_deg=math.degrees(bearing) % 360.0)
