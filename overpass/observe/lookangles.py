"""Topocentric look angles: azimuth, elevation, slant range, range rate.

The geometry is short. What matters is what goes into it:

* The satellite position must be **ITRF**, not TEME. That is enforced by the
  type, not by a comment -- :func:`look_angles` takes a state and converts it
  itself, refusing anything it cannot place.
* The station position is on the **WGS84 ellipsoid**, not a sphere. At
  mid-latitude the difference is 21 km of Earth radius, which is a real
  elevation error at low elevations where passes actually begin.
* The range rate uses the **Earth-fixed** velocity. This is where the
  ``-omega x r`` term in ``teme_to_pef`` earns its keep: use the inertial
  velocity by mistake and the Doppler curve comes out with the wrong amplitude,
  by up to about 0.46 km/s of range rate at the equator, which at 435 MHz is
  around 670 Hz of error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

import numpy as np

from ..propagate.frames import (
    DEFAULT_EOP,
    EOP,
    ITRFState,
    TEMEState,
    teme_to_itrf,
)
from .station import Station

#: Speed of light, km/s -- used for the Doppler shift derived from range rate.
C_KM_S = 299792.458


@dataclass(frozen=True)
class LookAngles:
    """Topocentric geometry of one satellite from one station over time."""

    station: Station
    times: tuple[datetime, ...]
    azimuth: np.ndarray          # rad, north through east
    elevation: np.ndarray        # rad, above the local horizontal
    range_km: np.ndarray         # slant range
    range_rate_km_s: np.ndarray  # positive means receding
    epoch_age_days: np.ndarray   # carried through from the propagation

    def __len__(self) -> int:
        return int(self.elevation.size)

    @property
    def azimuth_deg(self) -> np.ndarray:
        return np.rad2deg(self.azimuth)

    @property
    def elevation_deg(self) -> np.ndarray:
        return np.rad2deg(self.elevation)

    @property
    def clearance(self) -> np.ndarray:
        """Elevation above the station's horizon mask, radians."""
        return self.station.horizon.clearance(self.azimuth, self.elevation)

    @property
    def is_visible(self) -> np.ndarray:
        return self.clearance >= 0.0

    def doppler_hz(self, frequency_hz: float) -> np.ndarray:
        """Shift seen at the station: ``df = -f * rdot / c``.

        Negative range rate (approaching) gives a positive shift, which is the
        sign convention every radio operator expects: the signal arrives high
        and sweeps down through the nominal frequency at closest approach.
        """
        return -frequency_hz * self.range_rate_km_s / C_KM_S

    def __getitem__(self, index) -> "LookAngles":
        idx = [index] if isinstance(index, int) else index
        times = ((self.times[index],) if isinstance(index, int)
                 else tuple(np.asarray(self.times, dtype=object)[idx].tolist()))
        return LookAngles(station=self.station, times=times,
                          azimuth=self.azimuth[idx],
                          elevation=self.elevation[idx],
                          range_km=self.range_km[idx],
                          range_rate_km_s=self.range_rate_km_s[idx],
                          epoch_age_days=self.epoch_age_days[idx])

    def __repr__(self) -> str:
        return (f"LookAngles({self.station.name!r}, n={len(self)}, "
                f"max el {np.max(self.elevation_deg):.2f} deg, "
                f"min range {np.min(self.range_km):.1f} km)")


def look_angles(state: TEMEState | ITRFState, station: Station, *,
                eop: EOP = DEFAULT_EOP) -> LookAngles:
    """Azimuth, elevation, range and range rate of ``state`` from ``station``.

    Accepts TEME (and converts) or ITRF (and uses it), and nothing else. There
    is deliberately no code path that takes a bare position array: a caller who
    has one does not know what frame it is in, and that is the bug this whole
    package is arranged to prevent.
    """
    if isinstance(state, TEMEState):
        state = teme_to_itrf(state, eop)
    elif not isinstance(state, ITRFState):
        raise TypeError(
            f"look_angles needs a TEME or ITRF state, got {type(state).__name__}")

    site = station.ecef_km
    relative = state.position_km - site                  # (N, 3), ITRF
    # The station is fixed in ITRF, so the Earth-fixed satellite velocity *is*
    # the relative velocity. No extra term, provided the frame chain was right.
    relative_velocity = state.velocity_km_s

    sez = station.sez_matrix @ relative.T                 # (3, N)
    south, east, zenith = sez[0], sez[1], sez[2]

    range_km = np.linalg.norm(relative, axis=1)
    elevation = np.arcsin(np.clip(zenith / range_km, -1.0, 1.0))
    # atan2(East, -South) puts 0 at due north and increases through east.
    azimuth = np.mod(np.arctan2(east, -south), 2.0 * math.pi)
    range_rate = np.einsum("ij,ij->i", relative, relative_velocity) / range_km

    return LookAngles(station=station,
                      times=state.times,
                      azimuth=azimuth,
                      elevation=elevation,
                      range_km=range_km,
                      range_rate_km_s=range_rate,
                      epoch_age_days=state.epoch_age_days)


def look_angles_at(propagator, station: Station, times: Sequence[datetime], *,
                   eop: EOP = DEFAULT_EOP) -> LookAngles:
    """Propagate and reduce in one step. The common case."""
    return look_angles(propagator.at_many(list(times)), station, eop=eop)


def azimuth_to_compass(azimuth_rad: float) -> str:
    """16-point compass name, for a display that a human reads at 3 a.m."""
    points = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
              "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")
    index = int(round(math.degrees(azimuth_rad) / 22.5)) % 16
    return points[index]
