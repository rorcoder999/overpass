"""Propagation and mismatch losses, each modelled where it applies and refused
where it does not.

The organising principle: a loss term that is negligible at the frequency in
use should say so and contribute zero, not contribute a small plausible number
that makes the budget look thorough. And a loss term that is *large and
variable* should say that too, rather than collapsing to a comfortable average.

The four that matter for the links this tool is for:

* **Free space.** Exact, and the only term with no modelling choices in it.
* **Gaseous absorption.** Real but small below 10 GHz, and it scales roughly
  as the cosecant of elevation, so a 5-degree pass costs about eleven times a
  zenith pass. At 435 MHz that is 0.03 dB becoming 0.35 dB: worth having,
  never worth arguing about.
* **Rain.** Only above about 10 GHz. Below that this module returns exactly
  zero and says why. Above it, the method is implemented but the ITU-R P.838
  coefficients are gated behind an explicit confirmation, for the same reason
  the unverified modulations are.
* **Polarisation.** The interesting one at VHF/UHF, and the one most tools get
  wrong. See :func:`polarisation_loss_db`.

Plus pointing loss, which is about the antenna rather than the medium.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np

#: Speed of light, m/s.
C = 299792458.0
#: Earth mean radius, km -- used for the low-elevation air-mass correction.
EARTH_RADIUS_KM = 6371.0


class NotApplicable(ValueError):
    """A loss model was asked for a number outside its stated validity."""


class UnverifiedCoefficients(RuntimeError):
    """A model's coefficients have not been checked against a primary source."""


# --- free space -----------------------------------------------------------

def free_space_path_loss_db(range_km, frequency_ghz: float):
    """``FSPL = 20 log10(d_km) + 20 log10(f_GHz) + 92.45``.

    The 92.45 is ``20 log10(4 pi / c)`` with the units folded in. It is worth
    knowing that this is not really a "loss" -- nothing absorbs the energy; it
    is the spreading of a fixed power over a growing sphere, combined with the
    definition of an isotropic receiving aperture, which is where the frequency
    dependence sneaks in. A higher frequency does not attenuate more; a
    fixed-gain antenna at a higher frequency is simply smaller.
    """
    d = np.asarray(range_km, dtype=float)
    if np.any(d <= 0.0):
        raise ValueError("range must be positive")
    if frequency_ghz <= 0.0:
        raise ValueError("frequency must be positive")
    return 20.0 * np.log10(d) + 20.0 * math.log10(frequency_ghz) + 92.45


# --- atmosphere -----------------------------------------------------------

def specific_attenuation_oxygen_db_km(frequency_ghz: float) -> float:
    """Dry-air specific attenuation at sea level, dB/km.

    ITU-R P.676-3 Annex 2 approximation, valid for f <= 57 GHz at 1013 hPa and
    15 degrees C. Sanity anchor: 5.0e-3 dB/km at 1 GHz.
    """
    f = frequency_ghz
    return (7.19e-3
            + 6.09 / (f ** 2 + 0.227)
            + 4.81 / ((f - 57.0) ** 2 + 1.50)) * f ** 2 * 1e-3


def specific_attenuation_water_db_km(frequency_ghz: float,
                                     water_vapour_density: float = 7.5) -> float:
    """Water-vapour specific attenuation at sea level, dB/km.

    ITU-R P.676-3 Annex 2 approximation. ``water_vapour_density`` is in g/m3;
    7.5 is the standard reference atmosphere. A humid tropical site is nearer
    15-20, which roughly doubles the (already small) term below 10 GHz.
    """
    f, rho = frequency_ghz, water_vapour_density
    return (0.050
            + 0.0021 * rho
            + 3.6 / ((f - 22.2) ** 2 + 8.5)
            + 10.6 / ((f - 183.3) ** 2 + 9.0)
            + 8.9 / ((f - 325.4) ** 2 + 26.3)) * f ** 2 * rho * 1e-4


def zenith_gaseous_attenuation_db(frequency_ghz: float, *,
                                  water_vapour_density: float = 7.5,
                                  station_altitude_km: float = 0.0) -> float:
    """One-way zenith attenuation through the whole atmosphere, dB.

    Specific attenuation times an equivalent height, which is the standard
    slab approximation: the atmosphere is replaced by a uniform layer of the
    sea-level density and a height chosen to give the right integral.

    A station at altitude sits above part of the column. The exponential
    scale-height correction here is crude but honest: at 920 m it removes
    about 12% of the (already negligible) UHF term.
    """
    if frequency_ghz > 20.0:
        raise NotApplicable(
            f"{frequency_ghz} GHz is above this model's 20 GHz validity limit. "
            "The 22.235 GHz water line and the 60 GHz oxygen complex need the "
            "full line-by-line calculation of ITU-R P.676 Annex 1, which is "
            "not implemented here. Supply the attenuation directly instead of "
            "getting a confidently wrong number.")

    h_oxygen = 6.0                                   # km, f < 50 GHz
    h_water = 1.6 * (1.0 + 3.0 / ((frequency_ghz - 22.2) ** 2 + 5.0))

    oxygen = specific_attenuation_oxygen_db_km(frequency_ghz) * h_oxygen
    water = specific_attenuation_water_db_km(
        frequency_ghz, water_vapour_density) * h_water

    if station_altitude_km > 0.0:
        oxygen *= math.exp(-station_altitude_km / h_oxygen)
        water *= math.exp(-station_altitude_km / h_water)
    return oxygen + water


def air_mass(elevation_rad, *, station_altitude_km: float = 0.0,
             effective_height_km: float = 6.0):
    """Slant path length as a multiple of the zenith path.

    A flat atmosphere gives ``1/sin(elevation)``, which is the number everyone
    quotes and which diverges at the horizon. Real air is a shell on a sphere,
    so the true air mass tops out around 38 rather than going to infinity. This
    uses the spherical-shell chord, which is exact for a uniform slab on a
    round Earth and stays sensible all the way to 0 degrees.
    """
    el = np.asarray(elevation_rad, dtype=float)
    r = (EARTH_RADIUS_KM + station_altitude_km) / effective_height_km
    return np.sqrt((r * np.sin(el)) ** 2 + 2.0 * r + 1.0) - r * np.sin(el)


def gaseous_attenuation_db(frequency_ghz: float, elevation_rad, *,
                           water_vapour_density: float = 7.5,
                           station_altitude_km: float = 0.0):
    """Slant-path gaseous absorption, dB. This is the elevation-dependent term."""
    zenith = zenith_gaseous_attenuation_db(
        frequency_ghz, water_vapour_density=water_vapour_density,
        station_altitude_km=station_altitude_km)
    return zenith * air_mass(elevation_rad,
                             station_altitude_km=station_altitude_km)


# --- rain -----------------------------------------------------------------

#: ITU-R P.838-3 regression coefficients would go here. They are deliberately
#: absent: transcribing a coefficient table from memory is exactly the failure
#: mode this project is arranged to avoid, and the frequencies that need it are
#: not the frequencies this tool is for.
_P838_COEFFICIENTS: dict[float, tuple[float, float]] = {}

#: Below this, rain attenuation on a satellite link is not a real effect.
RAIN_RELEVANT_ABOVE_GHZ = 10.0


@dataclass(frozen=True)
class RainResult:
    attenuation_db: float
    applicable: bool
    note: str


def rain_attenuation_db(frequency_ghz: float, elevation_rad: float, *,
                        rain_rate_mm_h: float = 0.0,
                        station_altitude_km: float = 0.0,
                        latitude_rad: float = 0.0) -> RainResult:
    """Rain fade, modelled only where rain fade is a thing.

    Below 10 GHz this returns exactly zero and says why. Raindrops are
    millimetres across; at 435 MHz the wavelength is 69 cm and the scattering
    cross-section is negligible. Amateur satellite operators do not lose
    UHF links to rain, they lose them to Faraday rotation and to the
    neighbour's plasma television, and a budget that shows a rain line at UHF
    is telling its reader something false about which risks matter.
    """
    if frequency_ghz < RAIN_RELEVANT_ABOVE_GHZ:
        return RainResult(
            0.0, False,
            f"not modelled: at {frequency_ghz:.3f} GHz the wavelength is "
            f"{C / (frequency_ghz * 1e9) * 100:.0f} cm against raindrops of a "
            "few millimetres, so rain scattering is negligible. This is zero, "
            "not a small number.")
    if not _P838_COEFFICIENTS:
        raise UnverifiedCoefficients(
            f"{frequency_ghz} GHz is high enough for rain fade to matter, but "
            "the ITU-R P.838 specific-attenuation coefficients are not "
            "included in this build (see the comment in losses.py). Take k and "
            "alpha for your frequency and polarisation from P.838-3, and the "
            "rain height and 0.01% rain rate from P.839 and P.837, and pass "
            "the resulting attenuation in explicitly.")
    raise NotImplementedError


# --- polarisation ---------------------------------------------------------

class Polarisation(str, Enum):
    LINEAR = "linear"
    RHCP = "rhcp"
    LHCP = "lhcp"


def faraday_rotation_rad(frequency_hz: float, tec_electrons_m2: float, *,
                         magnetic_field_tesla: float = 5e-5,
                         elevation_rad: float = math.pi / 2) -> float:
    """Faraday rotation of a linearly polarised wave through the ionosphere.

    ``Omega = 2.36e4 * B_av * TEC / f^2`` radians, with B in tesla, TEC in
    electrons per square metre and f in hertz (ITU-R P.531).

    The f^-2 is what makes this a VHF/UHF problem and not a microwave one. At
    435 MHz with a quiet-daytime 10 TECU (1e17 el/m2) the rotation is about 36
    degrees; at 145 MHz the same ionosphere gives about 320 degrees. TEC varies
    by an order of magnitude between solar minimum night and solar maximum
    afternoon, so the rotation is not a constant you can calibrate out -- it
    changes during a single pass.
    """
    if frequency_hz <= 0.0:
        raise ValueError("frequency must be positive")
    # The slant path through the ionosphere is longer at low elevation, in the
    # same cosecant sense as the troposphere but referred to a ~350 km shell.
    obliquity = air_mass(elevation_rad, effective_height_km=350.0)
    return (2.36e4 * magnetic_field_tesla * tec_electrons_m2 * obliquity
            / frequency_hz ** 2)


def polarisation_loss_db(transmit: Polarisation, receive: Polarisation, *,
                         mismatch_angle_rad: float = 0.0,
                         transmit_axial_ratio_db: float = 0.0,
                         receive_axial_ratio_db: float = 0.0,
                         max_loss_db: float = 30.0) -> float:
    """Polarisation mismatch loss between two elliptically polarised antennas.

    The general expression (Balanis, *Antenna Theory*, section 2.12) covers
    every case with one formula::

        L = -10 log10( 1/2 + 1/2 * (4 r1 r2 + (r1^2-1)(r2^2-1) cos 2D)
                                   / ((r1^2+1)(r2^2+1)) )

    with r the axial ratios as linear ratios (1 for circular, infinite for
    linear) and D the tilt-angle difference. It reduces to the three cases
    people quote:

    * circular to circular, same sense: 0 dB, **independent of D**. This is
      exactly why amateur LEO work uses circular polarisation -- Faraday
      rotation rotates the tilt angle, and a circular antenna does not care.
    * circular to linear: 3.01 dB, always, whatever the rotation does.
    * linear to linear: ``-20 log10|cos D|``, which is 0 dB aligned, 3 dB at
      45 degrees, and unbounded at 90.

    That last one is the honest answer at VHF/UHF and it is why this function
    will not quietly hand back "3 dB" for a linear-to-linear pair: see
    :func:`faraday_polarisation_loss_statistics`.
    """
    def axial_ratio(db: float, polarisation: Polarisation) -> float:
        if polarisation is Polarisation.LINEAR:
            return math.inf
        return 10.0 ** (db / 20.0)

    r1 = axial_ratio(transmit_axial_ratio_db, transmit)
    r2 = axial_ratio(receive_axial_ratio_db, receive)
    opposite_sense = {transmit, receive} == {Polarisation.RHCP, Polarisation.LHCP}

    if math.isinf(r1) and math.isinf(r2):
        factor = math.cos(mismatch_angle_rad) ** 2
    elif math.isinf(r1) or math.isinf(r2):
        r = r2 if math.isinf(r1) else r1
        # One linear, one elliptical: the (r^2-1) term survives only for the
        # elliptical side, and the linear side's infinite ratio dominates.
        factor = 0.5 + 0.5 * (r ** 2 - 1.0) / (r ** 2 + 1.0) * math.cos(
            2.0 * mismatch_angle_rad)
    else:
        if opposite_sense:
            # A cross-polarised circular pair is the worst case; flipping the
            # sense of one antenna negates the co-rotating term.
            r2 = -r2
        factor = 0.5 + 0.5 * (
            (4.0 * r1 * r2 + (r1 ** 2 - 1.0) * (r2 ** 2 - 1.0)
             * math.cos(2.0 * mismatch_angle_rad))
            / ((r1 ** 2 + 1.0) * (r2 ** 2 + 1.0)))

    factor = max(factor, 1e-12)
    return min(-10.0 * math.log10(factor), max_loss_db)


@dataclass(frozen=True)
class PolarisationStatistics:
    """What linear-to-linear polarisation loss actually looks like at VHF/UHF."""

    median_db: float
    p90_db: float
    worst_db: float
    rotation_range_deg: tuple[float, float]
    note: str

    def __str__(self) -> str:
        return (f"median {self.median_db:.1f} dB, 90th percentile "
                f"{self.p90_db:.1f} dB, worst {self.worst_db:.1f} dB "
                f"(rotation {self.rotation_range_deg[0]:.0f}-"
                f"{self.rotation_range_deg[1]:.0f} deg)")


def faraday_polarisation_loss_statistics(
        frequency_hz: float, elevation_rad: float = math.pi / 2, *,
        tec_range: tuple[float, float] = (5e16, 1e18),
        samples: int = 512,
        max_loss_db: float = 30.0) -> PolarisationStatistics:
    """The distribution of linear-to-linear loss over a plausible TEC range.

    A single number is not available here and pretending otherwise is the lie
    the whole module exists to avoid. TEC between about 5 TECU (quiet night)
    and 100 TECU (solar-maximum afternoon, low latitude) is a reasonable span
    for a site in the tropics, and over that span the rotation at 145 MHz
    sweeps through many multiples of 90 degrees -- so the loss is sometimes
    0 dB and sometimes a total null, and the *distribution* is the answer.

    The practical conclusion is not "use this median in your budget". It is
    "do not run linear-to-linear at VHF/UHF", which is what every experienced
    operator will tell you and what this function shows numerically.
    """
    tec = np.linspace(tec_range[0], tec_range[1], samples)
    rotations = np.array([
        faraday_rotation_rad(frequency_hz, float(t), elevation_rad=elevation_rad)
        for t in tec])
    losses = np.array([
        polarisation_loss_db(Polarisation.LINEAR, Polarisation.LINEAR,
                             mismatch_angle_rad=float(omega),
                             max_loss_db=max_loss_db)
        for omega in rotations])

    degrees = np.rad2deg(rotations)
    nulls = float(np.mean(losses > 10.0)) * 100.0
    return PolarisationStatistics(
        median_db=float(np.median(losses)),
        p90_db=float(np.percentile(losses, 90)),
        worst_db=float(np.max(losses)),
        rotation_range_deg=(float(degrees.min()), float(degrees.max())),
        note=(f"linear-to-linear at {frequency_hz / 1e6:.1f} MHz: the loss "
              f"exceeds 10 dB for {nulls:.0f}% of the TEC range sampled. "
              "Use circular polarisation at one end, or accept deep fades."))


# --- pointing -------------------------------------------------------------

def pointing_loss_db(error_rad, beamwidth_3db_rad: float):
    """``L = 12 (theta_error / theta_3dB)^2`` dB.

    The standard parabolic approximation to a main lobe, exact by construction
    at the half-power points (12 x 0.25 = 3 dB) and good out to roughly one
    beamwidth. Beyond that the real pattern has nulls and sidelobes and this
    formula is meaningless, so it saturates rather than extrapolating.

    Worth noticing which antennas this matters for: a 13 dBi crossed Yagi has
    a beamwidth near 35 degrees and forgives a lot, while a 1.2 m dish at
    10 GHz has a beamwidth of 1.7 degrees and a half-degree tracking error
    costs a full dB.
    """
    if beamwidth_3db_rad <= 0.0:
        raise ValueError("beamwidth must be positive")
    ratio = np.abs(np.asarray(error_rad, dtype=float)) / beamwidth_3db_rad
    return np.where(ratio > 1.0, 12.0, 12.0 * ratio ** 2)


def beamwidth_from_gain_rad(gain_dbi: float, efficiency: float = 0.55) -> float:
    """Estimate the 3 dB beamwidth of a pencil-beam antenna from its gain.

    ``G ~= eta * (pi D / lambda)^2`` and ``theta_3dB ~= 70 lambda / D`` combine
    to give a gain-beamwidth product. Only valid for a single main lobe; a
    Yagi's published beamwidth is better than this estimate.
    """
    gain = 10.0 ** (gain_dbi / 10.0)
    return math.radians(math.sqrt(efficiency * 41253.0 / gain))
