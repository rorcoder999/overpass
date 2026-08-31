"""Doppler shift and the S-curve across a pass.

    df = -f * rdot / c

Negative range rate (approaching) gives a positive shift, so the signal arrives
high, sweeps down through the nominal frequency at closest approach, and
settles low. The steepest part of that curve is at TCA, which is exactly when
the operator most wants the receiver to stay locked -- so the *rate* of change
matters as much as the total excursion.

Orders of magnitude worth carrying in your head, for a 400 km LEO pass:

* 145 MHz: about +/- 3.4 kHz. A wide FM channel absorbs it; you can ignore it.
* 435 MHz: about +/- 10 kHz. Wider than a 9k6 GMSK channel, so the receiver
  must track or the link fails through the middle of the pass, which is the
  counter-intuitive part -- the best-geometry moment is the hardest one.
* 2.4 GHz: about +/- 56 kHz, and up to 1.5 kHz/s at TCA. At this point Doppler
  is no longer a correction, it is the dominant constraint on receiver design.

Relativistic terms are not modelled and would be silly to model: the transverse
Doppler correction at 7.7 km/s is a fractional 3.3e-10, which at 435 MHz is
0.14 Hz -- four orders of magnitude below the classical term and below any
oscillator you will use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

#: Speed of light, km/s.
C_KM_S = 299792.458


def doppler_shift_hz(frequency_hz: float, range_rate_km_s):
    """Classical one-way Doppler shift seen at the receiver."""
    return -frequency_hz * np.asarray(range_rate_km_s, dtype=float) / C_KM_S


def doppler_shift_two_way_hz(frequency_hz: float, range_rate_km_s):
    """Twice the one-way shift, for a transponder or a radar return."""
    return 2.0 * doppler_shift_hz(frequency_hz, range_rate_km_s)


def tuning_frequency_hz(frequency_hz: float, range_rate_km_s):
    """Where to actually set the dial: nominal plus the shift."""
    return frequency_hz + doppler_shift_hz(frequency_hz, range_rate_km_s)


@dataclass(frozen=True)
class DopplerCurve:
    """The S-curve over a pass, plus the numbers that constrain a receiver."""

    times: tuple[datetime, ...]
    frequency_hz: float
    shift_hz: np.ndarray
    rate_hz_s: np.ndarray

    @property
    def max_shift_hz(self) -> float:
        return float(np.max(self.shift_hz))

    @property
    def min_shift_hz(self) -> float:
        return float(np.min(self.shift_hz))

    @property
    def total_sweep_hz(self) -> float:
        return self.max_shift_hz - self.min_shift_hz

    @property
    def max_rate_hz_s(self) -> float:
        """Steepest slope, which occurs at closest approach."""
        return float(np.max(np.abs(self.rate_hz_s)))

    @property
    def zero_crossing(self) -> datetime | None:
        """When the shift passes through zero -- the moment of closest approach."""
        sign = np.sign(self.shift_hz)
        changes = np.nonzero(np.diff(sign))[0]
        if changes.size == 0:
            return None
        i = int(changes[0])
        # Linear interpolation is plenty: the curve is smooth and the samples
        # are seconds apart.
        a, b = self.shift_hz[i], self.shift_hz[i + 1]
        fraction = 0.0 if a == b else a / (a - b)
        span = (self.times[i + 1] - self.times[i]).total_seconds()
        return self.times[i] + (self.times[i + 1] - self.times[i]) * 0 + \
            __import__("datetime").timedelta(seconds=fraction * span)

    def channel_verdict(self, channel_bandwidth_hz: float) -> str:
        """Whether the excursion fits in the channel, in one sentence."""
        if self.total_sweep_hz <= channel_bandwidth_hz:
            return (f"total sweep {self.total_sweep_hz / 1e3:.1f} kHz fits in a "
                    f"{channel_bandwidth_hz / 1e3:.1f} kHz channel: no tracking "
                    "needed")
        return (f"total sweep {self.total_sweep_hz / 1e3:.1f} kHz exceeds the "
                f"{channel_bandwidth_hz / 1e3:.1f} kHz channel, and the worst "
                f"slope is {self.max_rate_hz_s:.0f} Hz/s: the receiver must "
                "track, and it must track fastest at closest approach")

    def summary(self) -> str:
        return (f"{self.frequency_hz / 1e6:.3f} MHz: "
                f"{self.min_shift_hz / 1e3:+.2f} to {self.max_shift_hz / 1e3:+.2f} kHz "
                f"({self.total_sweep_hz / 1e3:.2f} kHz sweep), "
                f"peak rate {self.max_rate_hz_s:.0f} Hz/s")


def doppler_curve(look_angles, frequency_hz: float) -> DopplerCurve:
    """Build the S-curve from a :class:`~overpass.observe.LookAngles` series.

    The range rate this uses comes from the Earth-fixed velocity, which is the
    only reason the numbers are right: an inertial range rate would put the
    curve's amplitude out by hundreds of Hz at UHF.
    """
    shift = doppler_shift_hz(frequency_hz, look_angles.range_rate_km_s)
    seconds = np.array([(t - look_angles.times[0]).total_seconds()
                        for t in look_angles.times])
    rate = np.gradient(shift, seconds) if seconds.size > 1 else np.zeros_like(shift)
    return DopplerCurve(times=tuple(look_angles.times),
                        frequency_hz=frequency_hz,
                        shift_hz=shift, rate_hz_s=rate)
