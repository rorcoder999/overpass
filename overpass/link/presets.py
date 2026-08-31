"""Worked example configurations.

**Every number in this file is a placeholder.** They are plausible values for
the kind of station described, taken from typical published specifications,
and they are here so the tool does something useful before anyone has measured
anything. They are not your station.

The ones most worth replacing with measured values, in order of how much they
move the margin:

1. **Receive antenna gain.** A published Yagi figure is optimistic by 1-2 dB
   once it is mounted near a roof and fed with a real balun.
2. **Feedline loss.** Measurable in ten minutes with a noise source and a
   receiver, and usually worse than the cable's datasheet after a few years
   outdoors.
3. **Satellite EIRP.** Often published by the operator or the AMSAT
   organisation; guessing costs several dB.
4. **Required Eb/N0.** From the modem's datasheet, not from a textbook curve.
   The gap between the two is the implementation loss, which is why this
   module's default of 2 dB is a placeholder too.

Everything else -- system noise temperature, atmospheric absorption,
polarisation -- the models compute, and those are the parts you can trust
without measuring.
"""

from __future__ import annotations

import math

from .budget import Antenna, LinkBudget, Receiver, Transmitter
from .losses import Polarisation, beamwidth_from_gain_rad
from .modcod import LORA, get


def uhf_9k6_cubesat() -> LinkBudget:
    """435 MHz, 9600 bps GMSK downlink from a cubesat to a club station.

    The typical amateur satellite case. Note the polarisation: the spacecraft
    is a linear monopole, because a cubesat has nowhere to put a circular
    antenna, and the ground station is circular, because that is the only way
    to survive Faraday rotation. The 3 dB that costs is a bargain against the
    alternative -- see ``faraday_polarisation_loss_statistics``.
    """
    return LinkBudget(
        transmitter=Transmitter(
            name="cubesat UHF downlink",
            power_w=1.0,                       # PLACEHOLDER
            antenna=Antenna("quarter-wave monopole", gain_dbi=0.0,
                            polarisation=Polarisation.LINEAR),
            feed_loss_db=0.5),                 # PLACEHOLDER
        receiver=Receiver(
            name="club ground station",
            antenna=Antenna("2 x 10-element crossed Yagi", gain_dbi=13.0,
                            polarisation=Polarisation.RHCP,
                            beamwidth_rad=math.radians(35.0),
                            axial_ratio_db=2.0),
            feed_loss_db=2.0,                  # PLACEHOLDER: 25 m of RG-213
            lna_noise_figure_db=1.0,
            lna_gain_db=20.0,
            lna_at_antenna=True,               # masthead preamp
            backend_noise_figure_db=8.0,       # a typical SDR dongle
            pointing_error_rad=math.radians(5.0)),
        frequency_hz=435.5e6,
        bit_rate_bps=9600.0,
        modcod=get("GMSK BT=0.25"),
        implementation_loss_db=2.0,
        station_altitude_km=0.92)


def uhf_9k6_cubesat_linear_ground() -> LinkBudget:
    """The same link with a linear ground antenna, to show what that costs.

    This is the configuration a tool that models "3 dB of polarisation loss"
    would rate as *better* than the circular one, since 3 dB is what it would
    charge either way. What actually happens is that the loss swings between
    0 dB and a total null as the ionosphere rotates the plane of polarisation,
    several times during a single pass at UHF.
    """
    reference = uhf_9k6_cubesat()
    return LinkBudget(
        transmitter=reference.transmitter,
        receiver=Receiver(
            **{**reference.receiver.__dict__,
               "antenna": Antenna("2 x 10-element Yagi (linear)", gain_dbi=14.5,
                                  polarisation=Polarisation.LINEAR,
                                  beamwidth_rad=math.radians(35.0))}),
        frequency_hz=reference.frequency_hz,
        bit_rate_bps=reference.bit_rate_bps,
        modcod=reference.modcod,
        implementation_loss_db=reference.implementation_loss_db,
        station_altitude_km=reference.station_altitude_km)


def vhf_1k2_downlink() -> LinkBudget:
    """145.9 MHz, 1200 bps DBPSK.

    Worth having for the contrast: at VHF the galactic background is about
    330 K, so the receiver's own noise figure hardly matters at all and a
    masthead preamp buys almost nothing. The dominant impairment is Faraday
    rotation, which at 145 MHz sweeps through several full turns per pass.
    """
    return LinkBudget(
        transmitter=Transmitter(
            name="satellite VHF downlink",
            power_w=1.0,
            antenna=Antenna("dipole", gain_dbi=0.0,
                            polarisation=Polarisation.LINEAR),
            feed_loss_db=0.5),
        receiver=Receiver(
            name="club ground station",
            antenna=Antenna("2 x 7-element crossed Yagi", gain_dbi=11.0,
                            polarisation=Polarisation.RHCP,
                            beamwidth_rad=math.radians(45.0),
                            axial_ratio_db=2.0),
            feed_loss_db=1.5,
            lna_noise_figure_db=1.0,
            lna_at_antenna=True,
            backend_noise_figure_db=8.0,
            pointing_error_rad=math.radians(6.0)),
        frequency_hz=145.9e6,
        bit_rate_bps=1200.0,
        modcod=get("DBPSK"),
        station_altitude_km=0.92)


def sband_downlink() -> LinkBudget:
    """2.4 GHz, 500 kbps QPSK with rate-1/2 convolutional coding.

    Where the trades invert. Sky noise has vanished, so the receiver's noise
    figure now dominates and a masthead LNA is essential rather than nice.
    Faraday rotation is negligible (about 1 degree), so linear polarisation
    becomes viable. Pointing becomes the problem instead: a 1.2 m dish has a
    6-degree beam here, and it needs to be tracked.
    """
    dish_gain = 27.0
    return LinkBudget(
        transmitter=Transmitter(
            name="satellite S-band downlink",
            power_w=2.0,
            antenna=Antenna("patch", gain_dbi=6.0,
                            polarisation=Polarisation.RHCP,
                            axial_ratio_db=3.0),
            feed_loss_db=1.0),
        receiver=Receiver(
            name="1.2 m dish",
            antenna=Antenna("1.2 m offset dish", gain_dbi=dish_gain,
                            polarisation=Polarisation.RHCP,
                            beamwidth_rad=beamwidth_from_gain_rad(dish_gain),
                            axial_ratio_db=1.0),
            feed_loss_db=3.0,
            lna_noise_figure_db=1.2,
            lna_at_antenna=True,
            backend_noise_figure_db=8.0,
            pointing_error_rad=math.radians(1.0)),
        frequency_hz=2.4e9,
        bit_rate_bps=500e3,
        modcod=get("BPSK r=1/2 K=7 Viterbi (soft)"),
        target_ber=1e-5,
        station_altitude_km=0.92)


def balloon_lora(spreading_factor: int = 9) -> LinkBudget:
    """434 MHz LoRa from a high-altitude balloon payload to a chase car.

    100 mW into a quarter-wave wire, received on a whip on a car roof. The
    numbers look hopeless by satellite standards and the link works anyway,
    because LoRa demodulates below the noise floor: SF9 needs -12.5 dB of SNR,
    which is what buys back the missing antenna gain.

    Note the required Eb/N0 here is *derived* from the datasheet SNR figure
    rather than taken from a modulation table -- see
    :class:`~overpass.link.modcod.ChannelSnrScheme`.
    """
    scheme = LORA[f"SF{spreading_factor}"]
    return LinkBudget(
        transmitter=Transmitter(
            name="balloon payload",
            power_w=0.1,
            antenna=Antenna("quarter-wave wire under the payload", gain_dbi=2.0,
                            polarisation=Polarisation.LINEAR),
            feed_loss_db=0.3),
        receiver=Receiver(
            name="chase car",
            antenna=Antenna("magnetic-mount whip", gain_dbi=3.0,
                            polarisation=Polarisation.LINEAR),
            feed_loss_db=1.0,
            lna_noise_figure_db=3.0,
            lna_at_antenna=False,
            backend_noise_figure_db=8.0,
            # A car roof at 434 MHz sees a lot of warm ground and a lot of
            # ignition noise; 300 K is generous rather than pessimistic.
            antenna_temperature_k=300.0),
        frequency_hz=434.0e6,
        bit_rate_bps=scheme.bit_rate_bps,
        modcod=scheme,
        implementation_loss_db=3.0,
        # A balloon is 30 km up, not 400: Faraday rotation is a non-issue
        # because the path never leaves the neutral atmosphere.
        tec_electrons_m2=0.0,
        station_altitude_km=0.9)


PRESETS = {
    "uhf-9k6": uhf_9k6_cubesat,
    "uhf-9k6-linear": uhf_9k6_cubesat_linear_ground,
    "vhf-1k2": vhf_1k2_downlink,
    "s-band": sband_downlink,
    "balloon-lora": balloon_lora,
}
