"""International Standard Atmosphere, ground to 32 km.

A balloon flight spends its whole life inside this, unlike a satellite, so the
atmosphere stops being a small correction and becomes the thing that sets the
flight profile. Two consequences the model has to get right:

* **Burst altitude** is where the balloon's envelope reaches its rated
  diameter, and the envelope expands as the ambient density falls. At 30 km
  the density is about 1.5% of sea level, so a latex balloon that leaves the
  ground 2 m across bursts at around 8 m.
* **Descent rate** under a parachute goes as ``1/sqrt(rho)``. That is why a
  payload falls out of the stratosphere at 30 m/s and lands at 5 m/s, and why
  "the descent takes about as long as the ascent" is wrong -- descent is much
  faster at the top and the whole thing takes roughly a third of the time.

Valid to 32 km (ISO 2533 layers 0-3). Above that it raises rather than
extrapolating, since no latex sounding balloon gets there anyway.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: Sea-level ISA conditions.
P0 = 101325.0          # Pa
T0 = 288.15            # K
RHO0 = 1.225           # kg/m3
#: Specific gas constant for dry air, J/(kg K).
R_AIR = 287.0528
G0 = 9.80665           # m/s2

#: (base altitude m, base temperature K, lapse rate K/m, base pressure Pa)
_LAYERS = (
    (0.0, 288.15, -0.0065, 101325.0),
    (11000.0, 216.65, 0.0, 22632.06),
    (20000.0, 216.65, 0.001, 5474.889),
    (32000.0, 228.65, 0.0028, 868.019),
)

CEILING_M = 32000.0


class AboveModelCeiling(ValueError):
    """Asked for conditions above the implemented ISA layers."""


def _layer(altitude_m: float):
    for base_h, base_t, lapse, base_p in reversed(_LAYERS[:-1]):
        if altitude_m >= base_h:
            return base_h, base_t, lapse, base_p
    return _LAYERS[0]


def temperature_k(altitude_m):
    """ISA temperature. Note the isothermal tropopause from 11 to 20 km."""
    h = np.atleast_1d(np.asarray(altitude_m, dtype=float))
    if np.any(h > CEILING_M):
        raise AboveModelCeiling(
            f"{float(np.max(h)):.0f} m is above the {CEILING_M:.0f} m ceiling of "
            "the implemented ISA layers. No latex sounding balloon reaches it; "
            "if yours does, add the 32-47 km layer rather than extrapolating.")
    out = np.empty_like(h)
    for i, value in enumerate(h):
        base_h, base_t, lapse, _ = _layer(float(value))
        out[i] = base_t + lapse * (value - base_h)
    return out if out.size > 1 else float(out[0])


def pressure_pa(altitude_m):
    """ISA pressure, barometric formula per layer."""
    h = np.atleast_1d(np.asarray(altitude_m, dtype=float))
    temperature_k(h)                       # ceiling check
    out = np.empty_like(h)
    for i, value in enumerate(h):
        base_h, base_t, lapse, base_p = _layer(float(value))
        top = base_t + lapse * (value - base_h)
        if lapse == 0.0:
            out[i] = base_p * math.exp(-G0 * (value - base_h) / (R_AIR * base_t))
        else:
            out[i] = base_p * (top / base_t) ** (-G0 / (lapse * R_AIR))
    return out if out.size > 1 else float(out[0])


def density_kg_m3(altitude_m):
    """ISA density from the ideal gas law. This is the one the flight uses."""
    return np.asarray(pressure_pa(altitude_m)) / (
        R_AIR * np.asarray(temperature_k(altitude_m)))


def density_ratio(altitude_m):
    """Density as a fraction of sea level -- the number that drives everything."""
    return np.asarray(density_kg_m3(altitude_m)) / RHO0


def speed_of_sound_m_s(altitude_m):
    """Included because a fast descent from 30 km gets closer to it than people expect."""
    return np.sqrt(1.4 * R_AIR * np.asarray(temperature_k(altitude_m)))


@dataclass(frozen=True)
class AtmosphericConditions:
    altitude_m: float
    temperature_k: float
    pressure_pa: float
    density_kg_m3: float

    @property
    def temperature_c(self) -> float:
        return self.temperature_k - 273.15

    @property
    def density_ratio(self) -> float:
        return self.density_kg_m3 / RHO0

    def __str__(self) -> str:
        return (f"{self.altitude_m / 1000:5.1f} km: {self.temperature_c:+6.1f} C, "
                f"{self.pressure_pa / 100:7.1f} hPa, "
                f"{self.density_ratio * 100:5.2f}% of sea-level density")


def conditions(altitude_m: float) -> AtmosphericConditions:
    return AtmosphericConditions(
        altitude_m=altitude_m,
        temperature_k=float(temperature_k(altitude_m)),
        pressure_pa=float(pressure_pa(altitude_m)),
        density_kg_m3=float(density_kg_m3(altitude_m)))


def balloon_diameter_m(launch_diameter_m: float, altitude_m) -> np.ndarray:
    """Envelope diameter as the balloon rises, at constant mass and temperature.

    The gas expands with the ambient pressure, so volume goes as ``1/rho`` and
    diameter as the cube root of that. Isothermal is a simplification -- the
    gas does cool -- but the pressure term dominates by an order of magnitude
    and this reproduces the observed 4x diameter growth to 30 km.
    """
    return launch_diameter_m * np.asarray(density_ratio(altitude_m)) ** (-1.0 / 3.0)


def burst_altitude_m(launch_diameter_m: float, burst_diameter_m: float) -> float:
    """Altitude at which the envelope reaches its rated burst diameter.

    Invert :func:`balloon_diameter_m` numerically, because the ISA layers make
    the density profile piecewise rather than analytic.
    """
    if burst_diameter_m <= launch_diameter_m:
        raise ValueError("burst diameter must exceed the launch diameter")
    heights = np.linspace(0.0, CEILING_M, 4001)
    diameters = balloon_diameter_m(launch_diameter_m, heights)
    if diameters[-1] < burst_diameter_m:
        raise ValueError(
            f"a {launch_diameter_m:.2f} m balloon only reaches "
            f"{diameters[-1]:.2f} m by {CEILING_M / 1000:.0f} km; it would float "
            "rather than burst within the modelled atmosphere")
    return float(np.interp(burst_diameter_m, diameters, heights))


def terminal_velocity_m_s(mass_kg: float, drag_area_m2: float,
                          altitude_m, *, drag_coefficient: float = 1.5):
    """Parachute descent rate, ``sqrt(2 m g / (rho C_d A))``.

    ``drag_area_m2`` is the canopy's projected area. The default drag
    coefficient of 1.5 is typical for a hemispherical parachute; a flat sheet
    is nearer 1.2 and a proper ram-air canopy is a different calculation
    entirely.

    The altitude dependence is the interesting part: rho at 30 km is 1.5% of
    sea level, so the same parachute descends about eight times faster up
    there. A payload that lands at 5 m/s leaves burst altitude at 40.
    """
    rho = np.asarray(density_kg_m3(altitude_m))
    return np.sqrt(2.0 * mass_kg * G0 / (rho * drag_coefficient * drag_area_m2))


def parachute_area_for_landing_speed(mass_kg: float, landing_speed_m_s: float, *,
                                     drag_coefficient: float = 1.5) -> float:
    """Size a canopy for a chosen landing speed. The design question, inverted."""
    if landing_speed_m_s <= 0.0:
        raise ValueError("landing speed must be positive")
    return (2.0 * mass_kg * G0
            / (RHO0 * drag_coefficient * landing_speed_m_s ** 2))
