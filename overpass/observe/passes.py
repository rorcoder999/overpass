"""Pass prediction by root-finding.

Finding a pass is a root-finding problem, not a sampling problem. The naive
approach -- step at 10 or 30 seconds and report the first and last sample above
the horizon -- has two failure modes, and both bite in practice:

* **AOS and LOS land on the sampling grid.** A 30-second step gives AOS
  uncertain by up to 30 seconds. That is worse than the element-set age
  contributes for anything under a week old, so it is the dominant error, and
  it is entirely self-inflicted.
* **Short low passes vanish.** A 2-degree maximum-elevation pass can be above
  the horizon for well under a minute. Sample coarsely and it is invisible;
  sample finely everywhere and a week of predictions for a full catalogue
  becomes slow enough that nobody runs it.

So: coarse-sample to *bracket* sign changes in the horizon clearance, then
Brent-refine each bracket to sub-second, then optimise on the refined interval
for maximum elevation and closest approach. Bracketing is cheap and vectorised;
refinement is expensive and happens only where a crossing exists.

Sub-second AOS is not a claim about reality -- see the epoch-age warnings, and
:doc:`validation`. It is a claim that the *numerics* are not the limiting
factor, which means the residual against an independent tool is telling you
about frames and element sets rather than about your own quantisation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from ..propagate.frames import DEFAULT_EOP, EOP
from ..propagate.sgp4_wrapper import SGP4Propagator
from .illumination import Illumination, Twilight, illumination
from .lookangles import LookAngles, azimuth_to_compass, look_angles
from .station import HorizonMask, Station

#: Coarse bracketing step. A third of the shortest plausible LEO pass, so a
#: crossing cannot hide between two samples.
DEFAULT_COARSE_STEP = timedelta(seconds=30)

#: Brent refinement tolerance, seconds.
REFINE_TOLERANCE_S = 1e-3


@dataclass(frozen=True)
class PassPoint:
    """One instant of a pass, with everything a display or a budget needs."""

    time: datetime
    azimuth: float          # rad
    elevation: float        # rad
    range_km: float
    range_rate_km_s: float

    @property
    def azimuth_deg(self) -> float:
        return math.degrees(self.azimuth)

    @property
    def elevation_deg(self) -> float:
        return math.degrees(self.elevation)

    @property
    def compass(self) -> str:
        return azimuth_to_compass(self.azimuth)

    def __repr__(self) -> str:
        return (f"{self.time.strftime('%Y-%m-%d %H:%M:%S')} "
                f"az {self.azimuth_deg:6.1f} ({self.compass:>3}) "
                f"el {self.elevation_deg:5.1f} rng {self.range_km:7.1f} km")


@dataclass(frozen=True)
class Pass:
    """One window during which the satellite is above the station's mask."""

    station: Station
    norad_id: int
    name: str

    aos: PassPoint                  # acquisition of signal: mask crossing, rising
    max_elevation: PassPoint        # highest point of the window
    tca: PassPoint                  # closest approach: minimum slant range
    los: PassPoint                  # loss of signal: mask crossing, setting

    epoch_age_days: float
    epoch_age_status: str

    #: True when the window was clipped by the search interval rather than by
    #: the horizon -- the pass was already in progress, or still running.
    partial_start: bool = False
    partial_end: bool = False

    #: Windows sharing a group index are one physical pass split by an
    #: obstruction in the horizon mask -- a chimney, a tree, a ridge.
    group: int = 0

    illumination: Illumination | None = None

    @property
    def duration(self) -> timedelta:
        return self.los.time - self.aos.time

    @property
    def duration_s(self) -> float:
        return self.duration.total_seconds()

    @property
    def is_optically_visible(self) -> bool:
        return (self.illumination is not None
                and bool(np.any(self.illumination.optically_visible)))

    @property
    def mask_limited(self) -> bool:
        """True when an obstruction above the mask's floor bounded this window.

        Distinguishes "the satellite set" from "it went behind the water tank",
        which is the difference between a pass you can wait out and one you
        should point a different antenna at.
        """
        horizon = self.station.horizon
        floor = horizon.minimum_elevation + 1e-9
        return bool(horizon.elevation_at(self.aos.azimuth) > floor
                    or horizon.elevation_at(self.los.azimuth) > floor)

    def summary(self) -> str:
        flags = []
        if self.partial_start or self.partial_end:
            flags.append("partial")
        if self.illumination is not None:
            flags.append(self.illumination.summary())
        if self.epoch_age_status != "fresh":
            flags.append(f"elements {self.epoch_age_status}")
        suffix = ("  [" + "; ".join(flags) + "]") if flags else ""
        return (f"{self.aos.time.strftime('%Y-%m-%d %H:%M:%S')} -> "
                f"{self.los.time.strftime('%H:%M:%S')}  "
                f"{self.duration_s / 60.0:4.1f} min  "
                f"max el {self.max_elevation.elevation_deg:5.1f} deg "
                f"({self.max_elevation.compass})  "
                f"AOS {self.aos.compass} LOS {self.los.compass}"
                f"{suffix}")

    def __repr__(self) -> str:
        return f"Pass({self.name!r}, {self.summary()})"


class PassFinder:
    """Finds passes of one object over one station.

    Holds the propagator and the station so the scalar functions the root
    finder calls are cheap closures rather than rebuilt each time.
    """

    def __init__(self, propagator: SGP4Propagator, station: Station, *,
                 eop: EOP = DEFAULT_EOP):
        self.propagator = propagator
        self.station = station
        self.eop = eop

    # --- scalar helpers the optimisers call ------------------------------

    def look_at(self, when: datetime) -> LookAngles:
        return look_angles(self.propagator.at(when), self.station, eop=self.eop)

    def _clearance(self, reference: datetime) -> Callable[[float], float]:
        """Horizon clearance in radians as a function of seconds from ``reference``."""
        def f(seconds: float) -> float:
            angles = self.look_at(reference + timedelta(seconds=float(seconds)))
            return float(angles.clearance[0])
        return f

    def _negative_elevation(self, reference: datetime) -> Callable[[float], float]:
        def f(seconds: float) -> float:
            angles = self.look_at(reference + timedelta(seconds=float(seconds)))
            return -float(angles.elevation[0])
        return f

    def _range(self, reference: datetime) -> Callable[[float], float]:
        def f(seconds: float) -> float:
            angles = self.look_at(reference + timedelta(seconds=float(seconds)))
            return float(angles.range_km[0])
        return f

    def _point_at(self, when: datetime) -> PassPoint:
        a = self.look_at(when)
        return PassPoint(time=when,
                         azimuth=float(a.azimuth[0]),
                         elevation=float(a.elevation[0]),
                         range_km=float(a.range_km[0]),
                         range_rate_km_s=float(a.range_rate_km_s[0]))

    # --- the search ------------------------------------------------------

    def find(self, start: datetime, stop: datetime, *,
             coarse_step: timedelta = DEFAULT_COARSE_STEP,
             twilight: Twilight | None = Twilight.CIVIL,
             illumination_samples: int = 25) -> list[Pass]:
        """All passes whose window overlaps ``[start, stop]``.

        ``twilight=None`` skips the illumination computation entirely, which is
        the right choice for a radio pass where it is irrelevant and roughly
        doubles the speed.
        """
        if stop <= start:
            raise ValueError("stop must be after start")
        step_s = coarse_step.total_seconds()
        if step_s <= 0:
            raise ValueError("coarse_step must be positive")

        n = int((stop - start).total_seconds() / step_s) + 1
        grid = [start + timedelta(seconds=i * step_s) for i in range(n)]
        if grid[-1] < stop:
            grid.append(stop)

        coarse = look_angles(self.propagator.at_many(grid), self.station,
                             eop=self.eop)
        clearance = coarse.clearance
        seconds = np.array([(t - start).total_seconds() for t in grid])

        windows = self._bracket_windows(start, seconds, clearance)

        passes: list[Pass] = []
        for window in windows:
            passes.append(self._build_pass(start, window, twilight,
                                           illumination_samples))
        self._assign_groups(passes, grid, coarse)
        return passes

    def _bracket_windows(self, reference: datetime, seconds: np.ndarray,
                         clearance: np.ndarray):
        """Turn coarse sign changes into refined (aos_s, los_s, partial) windows."""
        above = clearance >= 0.0
        f = self._clearance(reference)
        windows = []

        # Indices where the sampled clearance changes sign.
        changes = np.nonzero(np.diff(above.astype(np.int8)))[0]
        rising = [i for i in changes if not above[i]]
        setting = [i for i in changes if above[i]]

        aos_times = [brentq(f, seconds[i], seconds[i + 1], xtol=REFINE_TOLERANCE_S)
                     for i in rising]
        los_times = [brentq(f, seconds[i], seconds[i + 1], xtol=REFINE_TOLERANCE_S)
                     for i in setting]

        # A pass already in progress at the start of the search has no rising
        # crossing, and one still running at the end has no setting crossing.
        partial_start = bool(above[0])
        partial_end = bool(above[-1])
        if partial_start:
            aos_times.insert(0, float(seconds[0]))
        if partial_end:
            los_times.append(float(seconds[-1]))

        for k, (aos_s, los_s) in enumerate(zip(aos_times, los_times)):
            windows.append((aos_s, los_s,
                            partial_start and k == 0,
                            partial_end and k == len(aos_times) - 1))
        return windows

    def _build_pass(self, reference: datetime, window, twilight, samples: int) -> Pass:
        aos_s, los_s, partial_start, partial_end = window
        to_time = lambda s: reference + timedelta(seconds=float(s))  # noqa: E731

        # Nudge inside the window so the optimisers never evaluate exactly at a
        # root, where the elevation is stationary in the wrong way.
        span = los_s - aos_s
        inset = min(1e-3, span * 1e-6)

        peak = minimize_scalar(self._negative_elevation(reference),
                               bounds=(aos_s + inset, los_s - inset),
                               method="bounded",
                               options={"xatol": REFINE_TOLERANCE_S})
        closest = minimize_scalar(self._range(reference),
                                  bounds=(aos_s + inset, los_s - inset),
                                  method="bounded",
                                  options={"xatol": REFINE_TOLERANCE_S})

        aos = self._point_at(to_time(aos_s))
        los = self._point_at(to_time(los_s))
        max_el = self._point_at(to_time(peak.x))
        tca = self._point_at(to_time(closest.x))

        age = self.propagator.epoch_age(max_el.time)

        illum = None
        if twilight is not None:
            window_times = [to_time(s) for s in
                            np.linspace(aos_s, los_s, max(3, samples))]
            illum = illumination(self.propagator.at_many(window_times),
                                 self.station, twilight=twilight, eop=self.eop)

        return Pass(station=self.station,
                    norad_id=self.propagator.norad_id,
                    name=self.propagator.name,
                    aos=aos, max_elevation=max_el, tca=tca, los=los,
                    epoch_age_days=age.days,
                    epoch_age_status=age.status,
                    partial_start=partial_start,
                    partial_end=partial_end,
                    illumination=illum)

    def _assign_groups(self, passes: list[Pass], grid, coarse: LookAngles) -> None:
        """Mark windows that are one physical pass split by an obstruction.

        Two consecutive windows belong together when the satellite never went
        below the geometric horizon between them -- it went behind a building,
        not below the Earth. The coarse samples are enough to decide this; a
        satellite that dips below 0 degrees does so for minutes, not seconds.
        """
        if not passes:
            return
        times = np.array([(t - grid[0]).total_seconds() for t in grid])
        group = 0
        object.__setattr__(passes[0], "group", 0)
        for previous, current in zip(passes, passes[1:]):
            a = (previous.los.time - grid[0]).total_seconds()
            b = (current.aos.time - grid[0]).total_seconds()
            between = (times > a) & (times < b)
            still_up = between.any() and bool(
                np.all(coarse.elevation[between] > 0.0))
            if not still_up:
                group += 1
            object.__setattr__(current, "group", group)


def find_passes(propagator: SGP4Propagator, station: Station,
                start: datetime, stop: datetime, **kwargs) -> list[Pass]:
    """Convenience wrapper around :class:`PassFinder`."""
    return PassFinder(propagator, station,
                      eop=kwargs.pop("eop", DEFAULT_EOP)).find(
        start, stop, **kwargs)


def format_pass_table(passes: Sequence[Pass]) -> str:
    """A dense fixed-width table, the way an operations console shows them."""
    if not passes:
        return "no passes"
    header = (f"{'AOS (UTC)':>19} {'LOS':>8} {'dur':>6} {'max el':>7} "
              f"{'AOS az':>7} {'max az':>7} {'LOS az':>7} {'rng':>7}  notes")
    rows = [header, "-" * len(header)]
    for p in passes:
        notes = []
        if p.partial_start or p.partial_end:
            notes.append("partial")
        if p.illumination is not None and p.is_optically_visible:
            notes.append("VISIBLE")
        if p.epoch_age_status != "fresh":
            notes.append(p.epoch_age_status)
        rows.append(
            f"{p.aos.time.strftime('%Y-%m-%d %H:%M:%S'):>19} "
            f"{p.los.time.strftime('%H:%M:%S'):>8} "
            f"{p.duration_s / 60.0:5.1f}m "
            f"{p.max_elevation.elevation_deg:6.1f}  "
            f"{p.aos.azimuth_deg:6.1f}  "
            f"{p.max_elevation.azimuth_deg:6.1f}  "
            f"{p.los.azimuth_deg:6.1f}  "
            f"{p.tca.range_km:6.0f}  {' '.join(notes)}")
    return "\n".join(rows)
