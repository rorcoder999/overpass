"""The link budget chain, from transmitter power to margin, line by line.

::

    EIRP   = P_tx + G_tx - L_feed_tx
    FSPL   = 20 log10(d_km) + 20 log10(f_GHz) + 92.45
    T_sys  = T_ant + T_line + T_receiver          (Friis, referred to one plane)
    G/T    = G_rx - 10 log10(T_sys)
    C/N0   = EIRP - FSPL - L_atm - L_point - L_pol + G/T + 228.6
    Eb/N0  = C/N0 - 10 log10(R_b)
    Margin = Eb/N0 - (Eb/N0)_required

Every stage is a :class:`BudgetLine` so the whole thing prints as a table.
That is not decoration: link budgets are reviewed by arguing with individual
lines, and a function that returns one number cannot be argued with.

**The plane.** Noise temperature only means something referred to a stated
plane, and this module refers everything to the **antenna terminals** -- the
input of the feedline. Two consequences worth being explicit about:

* ``G_rx`` in the G/T is the *antenna* gain, with the feedline loss **not**
  subtracted. The feedline appears in ``T_sys`` instead. Subtracting it from
  the gain as well is the classic link-budget double count, and it is worth
  about 2 dB of imaginary margin on a typical amateur station.
* Where the low-noise amplifier sits therefore changes the answer. An LNA at
  the masthead sees the feedline loss *after* its own gain, so the feedline
  contributes almost nothing; the same LNA in the shack sees the loss ahead of
  it and pays for it twice over. :class:`Receiver` models both, and the
  difference on a 435 MHz station with 2 dB of coax is around 3 dB of G/T.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Sequence

import numpy as np

from .losses import (
    Polarisation,
    air_mass,
    free_space_path_loss_db,
    gaseous_attenuation_db,
    polarisation_loss_db,
    pointing_loss_db,
    rain_attenuation_db,
)
from .modcod import BOLTZMANN_DBW_K_HZ, ChannelSnrScheme, ModCod

#: Standard reference temperature for noise figures, K.
T0 = 290.0
#: Cosmic microwave background, K.
T_CMB = 2.725
#: Sky brightness at 408 MHz away from the galactic plane, K. The galactic
#: plane itself is an order of magnitude hotter, which is why a VHF pass
#: through the Milky Way is measurably worse.
T_SKY_408 = 20.0


def sky_temperature_k(frequency_hz: float, *, t_408: float = T_SKY_408) -> float:
    """Galactic background plus CMB, K.

    The synchrotron background follows a power law with spectral index near
    -2.7, so it dominates at VHF and vanishes by S-band: about 330 K at
    145 MHz, 17 K at 435 MHz, and effectively nothing at 2.4 GHz. This is why
    a 2 metre receiver's own noise figure barely matters and a 13 cm
    receiver's matters enormously.
    """
    return T_CMB + t_408 * (frequency_hz / 408e6) ** -2.7


def ground_spillover_fraction(elevation_rad, *, at_horizon: float = 0.35,
                              at_zenith: float = 0.05):
    """Fraction of the antenna pattern seeing warm ground rather than cold sky.

    A crude linear model, and labelled as such: the real number depends on the
    antenna's sidelobe and backlobe structure and on what is actually around
    the site. What it captures correctly is the shape -- a low-elevation pass
    is noisier as well as longer-through-the-atmosphere, and at UHF that
    matters more than the gaseous absorption does.
    """
    el = np.clip(np.asarray(elevation_rad, dtype=float), 0.0, math.pi / 2)
    return at_horizon + (at_zenith - at_horizon) * (el / (math.pi / 2))


@dataclass(frozen=True)
class Antenna:
    name: str
    gain_dbi: float
    polarisation: Polarisation = Polarisation.LINEAR
    #: 3 dB beamwidth. None means "not directional enough to matter", which
    #: suppresses the pointing-loss line rather than assuming zero error.
    beamwidth_rad: float | None = None
    #: 0 dB is perfectly circular; a real crossed Yagi is 1-3 dB.
    axial_ratio_db: float = 0.0

    def __post_init__(self) -> None:
        if self.polarisation is not Polarisation.LINEAR and self.axial_ratio_db < 0:
            raise ValueError("axial ratio is expressed as a positive dB value")


@dataclass(frozen=True)
class Transmitter:
    name: str
    power_w: float
    antenna: Antenna
    feed_loss_db: float = 0.0

    @property
    def power_dbw(self) -> float:
        if self.power_w <= 0.0:
            raise ValueError("transmit power must be positive")
        return 10.0 * math.log10(self.power_w)

    @property
    def eirp_dbw(self) -> float:
        return self.power_dbw + self.antenna.gain_dbi - self.feed_loss_db


@dataclass(frozen=True)
class Receiver:
    name: str
    antenna: Antenna
    #: Feedline loss between the antenna and the first amplifier, dB.
    feed_loss_db: float = 0.0
    feed_temperature_k: float = T0
    #: Noise figure of the first amplifier.
    lna_noise_figure_db: float = 1.0
    lna_gain_db: float = 20.0
    #: True when the LNA sits at the antenna, ahead of the feedline. This is
    #: the single cheapest several-dB improvement available to a UHF station.
    lna_at_antenna: bool = False
    #: Noise figure of everything after the LNA (receiver, SDR front end).
    backend_noise_figure_db: float = 8.0
    #: Antenna noise temperature. None means "compute it from the sky
    #: temperature and the ground spillover at this elevation", which is the
    #: elevation-dependent behaviour the budget needs.
    antenna_temperature_k: float | None = None
    pointing_error_rad: float = 0.0
    ground_temperature_k: float = 290.0

    def antenna_noise_temperature_k(self, frequency_hz: float,
                                    elevation_rad: float) -> float:
        if self.antenna_temperature_k is not None:
            return self.antenna_temperature_k
        spill = float(ground_spillover_fraction(elevation_rad))
        return ((1.0 - spill) * sky_temperature_k(frequency_hz)
                + spill * self.ground_temperature_k)

    def system_noise_temperature_k(self, frequency_hz: float,
                                   elevation_rad: float) -> float:
        """Friis noise temperature referred to the antenna terminals.

        Masthead LNA::

            T_sys = T_ant + T_lna + (L-1) T_feed / G_lna + T_backend / G_lna

        Shack LNA (feedline first)::

            T_sys = T_ant + (L-1) T_feed + L (T_lna + T_backend / G_lna)

        The second form multiplies the amplifier's own noise by the feedline
        loss. That factor is the whole argument for masthead preamps.
        """
        loss = 10.0 ** (self.feed_loss_db / 10.0)
        t_lna = (10.0 ** (self.lna_noise_figure_db / 10.0) - 1.0) * T0
        t_backend = (10.0 ** (self.backend_noise_figure_db / 10.0) - 1.0) * T0
        g_lna = 10.0 ** (self.lna_gain_db / 10.0)
        t_antenna = self.antenna_noise_temperature_k(frequency_hz, elevation_rad)

        if self.lna_at_antenna:
            return (t_antenna + t_lna
                    + (loss - 1.0) * self.feed_temperature_k / g_lna
                    + loss * t_backend / g_lna)
        return (t_antenna + (loss - 1.0) * self.feed_temperature_k
                + loss * (t_lna + t_backend / g_lna))

    def g_over_t_dbk(self, frequency_hz: float, elevation_rad: float) -> float:
        """Antenna gain over system noise temperature, dB/K.

        ``G`` here is the antenna gain with the feedline **not** subtracted --
        the feedline is already in ``T_sys``. See the module docstring.
        """
        t_sys = self.system_noise_temperature_k(frequency_hz, elevation_rad)
        return self.antenna.gain_dbi - 10.0 * math.log10(t_sys)


@dataclass(frozen=True)
class BudgetLine:
    """One row of the budget.

    ``value`` is always stored as the physical quantity, positive. ``kind``
    says how it enters the sum, and ``unit`` says what it is -- because two of
    these rows are temperatures in kelvin, and printing those under a "dB"
    heading is how a reviewer loses confidence in the whole table.
    """

    label: str
    value: float
    kind: str            # "gain" | "loss" | "derived" | "requirement"
    note: str = ""
    unit: str = "dB"

    @property
    def signed(self) -> float:
        """The value as it enters the running total."""
        return -self.value if self.kind == "loss" else self.value


@dataclass(frozen=True)
class LinkBudgetResult:
    """One evaluation of the chain, at one range and elevation."""

    lines: tuple[BudgetLine, ...]
    frequency_hz: float
    range_km: float
    elevation_rad: float
    eirp_dbw: float
    fspl_db: float
    system_noise_temperature_k: float
    g_over_t_dbk: float
    cn0_dbhz: float
    ebn0_db: float
    required_ebn0_db: float
    margin_db: float
    bit_rate_bps: float

    @property
    def closes(self) -> bool:
        return self.margin_db >= 0.0

    @property
    def elevation_deg(self) -> float:
        return math.degrees(self.elevation_rad)

    def table(self, *, width: int | None = None) -> str:
        """The line-by-line budget, which is how link budgets are reviewed."""
        width = width or max(len(line.label) for line in self.lines) + 2
        rows = [f"{'':{width}} {'value':>10} {'unit':<9} note",
                "-" * (width + 26)]
        for line in self.lines:
            marker = {"gain": "+", "loss": "-", "derived": "=",
                      "requirement": ">"}.get(line.kind, " ")
            # Losses print with an explicit minus so the column reads as a
            # running sum. Derived quantities keep their own sign, which for
            # G/T is usually negative and matters.
            shown = -line.value if line.kind == "loss" else line.value
            sign = "-" if shown < 0 else marker
            rows.append(f"{line.label:{width}} {sign}{abs(shown):9.2f} "
                        f"{line.unit:<9} {line.note}")
        return "\n".join(rows)

    def __repr__(self) -> str:
        verdict = "closes" if self.closes else "FAILS"
        return (f"LinkBudgetResult({self.elevation_deg:.1f} deg, "
                f"{self.range_km:.0f} km, margin {self.margin_db:+.1f} dB, "
                f"{verdict})")


@dataclass(frozen=True)
class LinkBudget:
    """A complete link: who transmits, who receives, on what, at what rate."""

    transmitter: Transmitter
    receiver: Receiver
    frequency_hz: float
    bit_rate_bps: float
    modcod: ModCod | ChannelSnrScheme | None = None
    target_ber: float = 1e-5
    #: Overrides the modcod's figure. Use this when the modem's datasheet
    #: gives a real measured number, which is always better than a table.
    required_ebn0_db: float | None = None
    #: Everything the models above do not cover: modem implementation loss,
    #: radome, connector losses, the ageing coax nobody wants to replace.
    implementation_loss_db: float = 2.0
    water_vapour_density: float = 7.5
    station_altitude_km: float = 0.0
    #: Total ionospheric electron content, el/m2, for the Faraday term. Only
    #: consulted when both ends are linearly polarised.
    tec_electrons_m2: float = 1e17
    #: Fixed mechanical polarisation misalignment, radians.
    polarisation_misalignment_rad: float = 0.0

    @property
    def frequency_ghz(self) -> float:
        return self.frequency_hz / 1e9

    def _required_ebn0(self) -> tuple[float, str]:
        if self.required_ebn0_db is not None:
            return self.required_ebn0_db, "supplied explicitly"
        if self.modcod is None:
            raise ValueError(
                "no modulation given and no required Eb/N0 supplied; the "
                "budget cannot produce a margin without one of them")
        if isinstance(self.modcod, ChannelSnrScheme):
            return self.modcod.implied_ebn0_db, self.modcod.source
        return (self.modcod.required_ebn0_db(self.target_ber),
                f"{self.modcod.name} at BER {self.target_ber:.0e}, "
                f"{self.modcod.source}")

    def polarisation_loss(self, elevation_rad: float) -> tuple[float, str]:
        """Polarisation mismatch, with Faraday rotation where it applies."""
        tx = self.transmitter.antenna
        rx = self.receiver.antenna
        both_linear = (tx.polarisation is Polarisation.LINEAR
                       and rx.polarisation is Polarisation.LINEAR)

        if not both_linear:
            loss = polarisation_loss_db(
                tx.polarisation, rx.polarisation,
                mismatch_angle_rad=self.polarisation_misalignment_rad,
                transmit_axial_ratio_db=tx.axial_ratio_db,
                receive_axial_ratio_db=rx.axial_ratio_db)
            circular_end = (tx.polarisation is not Polarisation.LINEAR
                            and rx.polarisation is not Polarisation.LINEAR)
            note = ("circular at both ends: Faraday rotation costs nothing, "
                    "only axial-ratio mismatch does" if circular_end else
                    "circular to linear: a fixed 3 dB, but immune to Faraday "
                    "rotation")
            return loss, note

        from .losses import faraday_rotation_rad
        rotation = faraday_rotation_rad(
            self.frequency_hz, self.tec_electrons_m2,
            elevation_rad=elevation_rad)
        total = rotation + self.polarisation_misalignment_rad
        loss = polarisation_loss_db(Polarisation.LINEAR, Polarisation.LINEAR,
                                    mismatch_angle_rad=total)
        return loss, (
            f"linear-to-linear: {math.degrees(rotation) % 360:.0f} deg of "
            f"Faraday rotation at TEC {self.tec_electrons_m2:.1e}. THIS IS NOT "
            "A CONSTANT -- see faraday_polarisation_loss_statistics()")

    def evaluate(self, range_km: float, elevation_rad: float) -> LinkBudgetResult:
        """Run the whole chain at one point on a pass."""
        tx, rx = self.transmitter, self.receiver

        eirp = tx.eirp_dbw
        fspl = float(free_space_path_loss_db(range_km, self.frequency_ghz))
        atmospheric = float(gaseous_attenuation_db(
            self.frequency_ghz, elevation_rad,
            water_vapour_density=self.water_vapour_density,
            station_altitude_km=self.station_altitude_km))
        rain = rain_attenuation_db(self.frequency_ghz, elevation_rad)
        pol_loss, pol_note = self.polarisation_loss(elevation_rad)

        if rx.antenna.beamwidth_rad:
            pointing = float(pointing_loss_db(rx.pointing_error_rad,
                                              rx.antenna.beamwidth_rad))
            pointing_note = (
                f"{math.degrees(rx.pointing_error_rad):.1f} deg error in a "
                f"{math.degrees(rx.antenna.beamwidth_rad):.1f} deg beam")
        else:
            pointing, pointing_note = 0.0, "antenna too broad to matter"

        t_sys = rx.system_noise_temperature_k(self.frequency_hz, elevation_rad)
        g_over_t = rx.g_over_t_dbk(self.frequency_hz, elevation_rad)

        cn0 = (eirp - fspl - atmospheric - rain.attenuation_db - pol_loss
               - pointing - self.implementation_loss_db
               + g_over_t - BOLTZMANN_DBW_K_HZ)
        ebn0 = cn0 - 10.0 * math.log10(self.bit_rate_bps)
        required, required_note = self._required_ebn0()

        t_antenna = rx.antenna_noise_temperature_k(self.frequency_hz, elevation_rad)
        lines = (
            BudgetLine("Tx power", tx.power_dbw, "gain",
                       f"{tx.power_w:g} W", unit="dBW"),
            BudgetLine("Tx antenna gain", tx.antenna.gain_dbi, "gain",
                       f"{tx.antenna.name} ({tx.antenna.polarisation.value})",
                       unit="dBi"),
            BudgetLine("Tx feed loss", tx.feed_loss_db, "loss", ""),
            BudgetLine("EIRP", eirp, "derived",
                       "effective isotropic radiated power", unit="dBW"),
            BudgetLine("Free space path loss", fspl, "loss",
                       f"{range_km:.0f} km at {self.frequency_hz / 1e6:.3f} MHz"),
            BudgetLine("Gaseous absorption", atmospheric, "loss",
                       f"{float(air_mass(elevation_rad)):.1f} air masses at "
                       f"{math.degrees(elevation_rad):.1f} deg elevation"),
            BudgetLine("Rain", rain.attenuation_db, "loss", rain.note),
            BudgetLine("Polarisation mismatch", pol_loss, "loss", pol_note),
            BudgetLine("Pointing", pointing, "loss", pointing_note),
            BudgetLine("Implementation", self.implementation_loss_db, "loss",
                       "modem loss, connectors, everything unmodelled"),
            BudgetLine("Rx antenna gain", rx.antenna.gain_dbi, "gain",
                       f"{rx.antenna.name}; feed loss is in T_sys, not here",
                       unit="dBi"),
            BudgetLine("Antenna temperature", t_antenna, "derived",
                       "supplied directly, not modelled"
                       if rx.antenna_temperature_k is not None else
                       f"sky {sky_temperature_k(self.frequency_hz):.0f} K plus "
                       f"{float(ground_spillover_fraction(elevation_rad)) * 100:.0f}% "
                       "ground spillover", unit="K"),
            BudgetLine("System noise temperature", t_sys, "derived",
                       "referred to the antenna terminals, LNA "
                       + ("at the masthead" if rx.lna_at_antenna
                          else "in the shack"), unit="K"),
            BudgetLine("G/T", g_over_t, "derived",
                       "antenna gain over T_sys; feed loss counted once, in "
                       "T_sys", unit="dB/K"),
            BudgetLine("Boltzmann", -BOLTZMANN_DBW_K_HZ, "gain",
                       "-10 log10(k)", unit="dBW/K/Hz"),
            BudgetLine("C/N0", cn0, "derived", "carrier over noise density",
                       unit="dB-Hz"),
            BudgetLine("Bit rate", 10.0 * math.log10(self.bit_rate_bps), "loss",
                       f"{self.bit_rate_bps:g} bit/s", unit="dB-Hz"),
            BudgetLine("Eb/N0", ebn0, "derived", "energy per bit over noise "
                       "density"),
            BudgetLine("Required Eb/N0", required, "requirement", required_note),
            BudgetLine("MARGIN", ebn0 - required, "derived",
                       "positive closes the link"),
        )

        return LinkBudgetResult(
            lines=lines, frequency_hz=self.frequency_hz, range_km=range_km,
            elevation_rad=elevation_rad, eirp_dbw=eirp, fspl_db=fspl,
            system_noise_temperature_k=t_sys, g_over_t_dbk=g_over_t,
            cn0_dbhz=cn0, ebn0_db=ebn0, required_ebn0_db=required,
            margin_db=ebn0 - required, bit_rate_bps=self.bit_rate_bps)

    def max_bit_rate_bps(self, range_km: float, elevation_rad: float, *,
                         margin_db: float = 0.0) -> float:
        """The rate at which the link closes with the given margin.

        Falls straight out of the chain: doubling the rate costs 3 dB, so the
        answer is a rearrangement rather than a search. Useful for the question
        an operator actually asks, which is not "does 9600 work" but "what is
        the fastest thing that works right now".
        """
        at_reference = self.evaluate(range_km, elevation_rad)
        surplus = at_reference.margin_db - margin_db
        return self.bit_rate_bps * 10.0 ** (surplus / 10.0)


# --- the headline output: margin swept across a pass ----------------------

@dataclass(frozen=True)
class PassLinkProfile:
    """Link margin as a function of time across one pass.

    This, not a single number at closest approach, is what the operator needs.
    A pass with 6 dB of margin at TCA and nothing at the edges is a two-minute
    contact inside an eight-minute pass, and the budget should say so.

    The usable-window boundaries are found by the same root-finding as AOS and
    LOS: coarse-sample the margin, bracket the sign changes, refine with Brent.
    Reporting them to the nearest sample would put a schedule out by as much as
    the sampling step, which is the mistake the pass finder already avoids.
    """

    times: tuple[datetime, ...]
    elevation_rad: np.ndarray
    range_km: np.ndarray
    margin_db: np.ndarray
    cn0_dbhz: np.ndarray
    ebn0_db: np.ndarray
    g_over_t_dbk: np.ndarray
    system_noise_temperature_k: np.ndarray
    required_ebn0_db: float
    #: (start, end) pairs during which the margin is at or above threshold.
    usable_windows: tuple[tuple[datetime, datetime], ...]
    threshold_db: float

    @property
    def usable_seconds(self) -> float:
        return sum((end - start).total_seconds()
                   for start, end in self.usable_windows)

    @property
    def pass_seconds(self) -> float:
        return (self.times[-1] - self.times[0]).total_seconds()

    @property
    def usable_fraction(self) -> float:
        return self.usable_seconds / self.pass_seconds if self.pass_seconds else 0.0

    @property
    def best_margin_db(self) -> float:
        return float(np.max(self.margin_db))

    def summary(self) -> str:
        if not self.usable_windows:
            return (f"link never closes: best margin {self.best_margin_db:+.1f} dB "
                    f"at {math.degrees(self.elevation_rad[int(np.argmax(self.margin_db))]):.0f} "
                    "deg elevation")
        parts = ", ".join(
            f"{start.strftime('%H:%M:%S')}-{end.strftime('%H:%M:%S')}"
            for start, end in self.usable_windows)
        return (f"usable {self.usable_seconds / 60.0:.1f} min of "
                f"{self.pass_seconds / 60.0:.1f} "
                f"({self.usable_fraction * 100:.0f}%): {parts}; "
                f"best margin {self.best_margin_db:+.1f} dB")


def sweep_look_angles(link: LinkBudget, look_angles, *,
                      threshold_db: float = 0.0) -> PassLinkProfile:
    """Evaluate the budget at every sample of a look-angle series."""
    from scipy.optimize import brentq

    times = list(look_angles.times)
    results = [link.evaluate(float(r), float(el))
               for r, el in zip(look_angles.range_km, look_angles.elevation)]

    margin = np.array([r.margin_db for r in results])
    seconds = np.array([(t - times[0]).total_seconds() for t in times])

    # Interpolate the margin curve to refine the crossings. The underlying
    # geometry is already sampled, so refining against an interpolant rather
    # than re-propagating keeps this cheap and is accurate to well under a
    # second on a curve this smooth.
    def margin_at(t_s: float) -> float:
        return float(np.interp(t_s, seconds, margin)) - threshold_db

    above = margin >= threshold_db
    windows: list[tuple[datetime, datetime]] = []
    edges: list[float] = []
    if above[0]:
        edges.append(float(seconds[0]))
    for i in np.nonzero(np.diff(above.astype(np.int8)))[0]:
        edges.append(brentq(margin_at, seconds[i], seconds[i + 1], xtol=1e-3))
    if above[-1]:
        edges.append(float(seconds[-1]))
    for start_s, end_s in zip(edges[0::2], edges[1::2]):
        windows.append((times[0] + timedelta(seconds=start_s),
                        times[0] + timedelta(seconds=end_s)))

    return PassLinkProfile(
        times=tuple(times),
        elevation_rad=np.asarray(look_angles.elevation, dtype=float),
        range_km=np.asarray(look_angles.range_km, dtype=float),
        margin_db=margin,
        cn0_dbhz=np.array([r.cn0_dbhz for r in results]),
        ebn0_db=np.array([r.ebn0_db for r in results]),
        g_over_t_dbk=np.array([r.g_over_t_dbk for r in results]),
        system_noise_temperature_k=np.array(
            [r.system_noise_temperature_k for r in results]),
        required_ebn0_db=results[0].required_ebn0_db,
        usable_windows=tuple(windows),
        threshold_db=threshold_db)


def sweep_pass(link: LinkBudget, propagator, station, satellite_pass, *,
               samples: int = 121, threshold_db: float = 0.0) -> PassLinkProfile:
    """Margin across one :class:`~overpass.observe.Pass`, AOS to LOS."""
    from ..observe.lookangles import look_angles

    span = (satellite_pass.los.time - satellite_pass.aos.time).total_seconds()
    times = [satellite_pass.aos.time + timedelta(seconds=span * i / (samples - 1))
             for i in range(samples)]
    angles = look_angles(propagator.at_many(times), station)
    return sweep_look_angles(link, angles, threshold_db=threshold_db)
