"""The chase-car view: where to point, how far, and when the link dies.

Everything in this module is the orbital code called with a balloon. There is
no separate look-angle maths, no separate link budget, no separate root finder.
:class:`~overpass.balloon.trajectory.BalloonTrajectory` satisfies the same
:class:`~overpass.propagate.source.PositionSource` protocol as
:class:`~overpass.propagate.sgp4_wrapper.SGP4Propagator`, so
:func:`~overpass.observe.look_angles`, :class:`~overpass.observe.PassFinder`,
:func:`~overpass.link.sweep_look_angles` and
:func:`~overpass.link.doppler_curve` all take it unchanged.

What the module adds is the framing a chase team needs rather than the framing
a satellite operator needs. A satellite pass is a window you wait for; a
balloon flight is a thing you drive after, and the questions are different:

* which way is it, right now, and how far
* when does it drop below my horizon -- and is that the terrain or the Earth
* where is it going to land, and how long have I got to get there
* will the link still close from where I am, or should I move first
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Sequence

import numpy as np

from ..link.budget import LinkBudget, PassLinkProfile, sweep_look_angles
from ..observe.lookangles import LookAngles, azimuth_to_compass, look_angles
from ..observe.station import Station
from .flight import FlightSummary, summarise
from .horizon import radio_horizon_km
from .trajectory import BalloonTrajectory


@dataclass(frozen=True)
class ChaseSnapshot:
    """Where to point right now."""

    time: datetime
    bearing_deg: float
    elevation_deg: float
    range_km: float
    altitude_m: float
    vertical_rate_m_s: float
    margin_db: float | None
    data_age: str

    @property
    def compass(self) -> str:
        return azimuth_to_compass(math.radians(self.bearing_deg))

    @property
    def phase(self) -> str:
        if self.vertical_rate_m_s > 0.5:
            return "ascending"
        if self.vertical_rate_m_s < -0.5:
            return "descending"
        return "float/burst"

    def __str__(self) -> str:
        margin = ("" if self.margin_db is None
                  else f", margin {self.margin_db:+.1f} dB")
        return (f"{self.time.strftime('%H:%M:%S')}  "
                f"bearing {self.bearing_deg:5.1f} ({self.compass}), "
                f"elevation {self.elevation_deg:+5.1f}, "
                f"range {self.range_km:6.1f} km, "
                f"altitude {self.altitude_m / 1000:5.2f} km "
                f"({self.phase}, {self.vertical_rate_m_s:+.1f} m/s){margin}\n"
                f"  {self.data_age}")


@dataclass(frozen=True)
class ChaseProfile:
    """The whole flight as seen from one chase position."""

    station: Station
    trajectory: BalloonTrajectory
    look: LookAngles
    flight: FlightSummary
    link: PassLinkProfile | None
    #: Times at which the payload crosses the station's horizon mask.
    horizon_crossings: tuple[tuple[datetime, str], ...]

    @property
    def times(self) -> tuple[datetime, ...]:
        return self.look.times

    @property
    def max_range_km(self) -> float:
        return float(np.max(self.look.range_km))

    @property
    def visible_fraction(self) -> float:
        return float(np.mean(self.look.is_visible))

    def snapshot(self, when: datetime,
                 link: LinkBudget | None = None) -> ChaseSnapshot:
        angles = look_angles(self.trajectory.at(when), self.station)
        margin = None
        if link is not None:
            margin = link.evaluate(float(angles.range_km[0]),
                                   float(angles.elevation[0])).margin_db
        return ChaseSnapshot(
            time=when,
            bearing_deg=float(angles.azimuth_deg[0]),
            elevation_deg=float(angles.elevation_deg[0]),
            range_km=float(angles.range_km[0]),
            altitude_m=self.trajectory.altitude_m(when),
            vertical_rate_m_s=self.trajectory.vertical_rate_m_s(when),
            margin_db=margin,
            data_age=str(self.trajectory.epoch_age(when)))

    def time_to_landing(self, now: datetime) -> timedelta:
        return self.flight.landing_time - now

    def drive_brief(self, now: datetime) -> str:
        """What to do next, in the form a co-driver can read out loud."""
        remaining = self.time_to_landing(now)
        snapshot = self.snapshot(now)
        landing_range, landing_bearing = self.landing_from_station()
        lines = [
            str(snapshot),
            f"  landing predicted {landing_range:.1f} km away on a bearing of "
            f"{landing_bearing:.0f} deg "
            f"({azimuth_to_compass(math.radians(landing_bearing))})",
        ]
        if remaining.total_seconds() > 0:
            lines.append(
                f"  {remaining.total_seconds() / 60:.0f} minutes until landing")
        else:
            lines.append("  landed")
        below = [t for t, kind in self.horizon_crossings
                 if kind == "sets" and t > now]
        if below:
            lines.append(
                f"  drops below the horizon at {below[0].strftime('%H:%M:%S')} "
                f"({(below[0] - now).total_seconds() / 60:.0f} min)")
        if self.link is not None and self.link.usable_windows:
            last = self.link.usable_windows[-1][1]
            if last > now:
                lines.append(
                    f"  link margin holds until {last.strftime('%H:%M:%S')}")
        return "\n".join(lines)

    def landing_from_station(self) -> tuple[float, float]:
        """(range km, bearing degrees) from the chase station to the landing."""
        landing = self.trajectory.landing
        angles = look_angles(self.trajectory.at(landing.time), self.station)
        return float(angles.range_km[0]), float(angles.azimuth_deg[0])

    def summary(self) -> str:
        rows = [self.trajectory.summary(), str(self.flight), "",
                f"from {self.station.name}: max range {self.max_range_km:.1f} km, "
                f"above the horizon mask for "
                f"{self.visible_fraction * 100:.0f}% of the flight"]
        peak_altitude = self.flight.burst_altitude_m
        rows.append(
            f"radio horizon at burst: "
            f"{float(radio_horizon_km(self.station.altitude_m, peak_altitude)):.0f} km "
            f"geometric, "
            f"{float(radio_horizon_km(self.station.altitude_m, peak_altitude, k_factor=4 / 3)):.0f} km "
            "with standard refraction")
        if self.link is not None:
            rows.append(f"link: {self.link.summary()}")
        for when, kind in self.horizon_crossings:
            phrase = ("rises above the horizon mask" if kind == "rises"
                      else "sets below the horizon mask")
            rows.append(f"  {when.strftime('%H:%M:%S')}  payload {phrase}")
        return "\n".join(rows)


def chase_profile(trajectory: BalloonTrajectory, station: Station, *,
                  link: LinkBudget | None = None,
                  samples: int = 400) -> ChaseProfile:
    """Reduce a flight to what one chase position sees of it.

    The horizon crossings are found the same way AOS and LOS are for a
    satellite -- bracket a sign change in the clearance and refine -- so the
    answer is a time rather than a sample index. That matters more here than it
    does for a satellite: a balloon crosses the horizon slowly, so a coarse
    sampler is uncertain by minutes rather than seconds.
    """
    from scipy.optimize import brentq

    span = (trajectory.stop - trajectory.start).total_seconds()
    times = [trajectory.start + timedelta(seconds=span * i / (samples - 1))
             for i in range(samples)]
    angles = look_angles(trajectory.at_many(times), station)

    seconds = np.array([(t - trajectory.start).total_seconds() for t in times])
    clearance = angles.clearance

    def clearance_at(t_s: float) -> float:
        when = trajectory.start + timedelta(seconds=float(t_s))
        return float(look_angles(trajectory.at(when), station).clearance[0])

    crossings: list[tuple[datetime, str]] = []
    above = clearance >= 0.0
    for i in np.nonzero(np.diff(above.astype(np.int8)))[0]:
        root = brentq(clearance_at, seconds[i], seconds[i + 1], xtol=1e-3)
        crossings.append((trajectory.start + timedelta(seconds=root),
                          "rises" if not above[i] else "sets"))

    profile = sweep_look_angles(link, angles) if link is not None else None
    return ChaseProfile(station=station, trajectory=trajectory, look=angles,
                        flight=summarise(trajectory), link=profile,
                        horizon_crossings=tuple(crossings))


def best_chase_position(trajectory: BalloonTrajectory,
                        candidates: Sequence[Station], *,
                        link: LinkBudget | None = None,
                        samples: int = 200) -> tuple[Station, ChaseProfile]:
    """Pick the candidate position with the most usable link time.

    Ties broken by shortest distance to the predicted landing, because the
    flight ends with a walk across a field and that is the part that goes
    wrong.
    """
    if not candidates:
        raise ValueError("no candidate positions given")
    scored = []
    for station in candidates:
        profile = chase_profile(trajectory, station, link=link, samples=samples)
        usable = (profile.link.usable_seconds if profile.link is not None
                  else profile.visible_fraction)
        # Sort key stops at the name so two Station objects are never compared;
        # dataclasses are not ordered and the tie-break would raise.
        scored.append(((usable, -profile.landing_from_station()[0], station.name),
                       station, profile))
    scored.sort(key=lambda row: row[0], reverse=True)
    return scored[0][1], scored[0][2]
