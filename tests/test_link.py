"""Link budget tests.

The centrepiece is ``test_hand_computed_worked_example``, which writes every
stage of the chain out longhand and asserts the code reproduces it. A link
budget that is only checked against itself is not checked at all.

The rest fall into three groups: closed forms against their textbook values,
limiting cases of the loss models (which is where a sign error shows up), and
the properties that must hold for the chain as a whole.
"""

import math
from datetime import timedelta

import numpy as np
import pytest

from overpass.ingest.tle import parse_tle_file
from overpass.link.budget import (
    Antenna,
    LinkBudget,
    Receiver,
    Transmitter,
    ground_spillover_fraction,
    sky_temperature_k,
    sweep_pass,
)
from overpass.link.doppler import (
    doppler_curve,
    doppler_shift_hz,
    doppler_shift_two_way_hz,
    tuning_frequency_hz,
)
from overpass.link.losses import (
    NotApplicable,
    Polarisation,
    UnverifiedCoefficients,
    air_mass,
    beamwidth_from_gain_rad,
    faraday_polarisation_loss_statistics,
    faraday_rotation_rad,
    free_space_path_loss_db,
    gaseous_attenuation_db,
    pointing_loss_db,
    polarisation_loss_db,
    rain_attenuation_db,
    zenith_gaseous_attenuation_db,
)
from overpass.link.modcod import (
    LORA,
    UnverifiedModCod,
    ebn0_for_bpsk,
    ebn0_for_coherent_fsk,
    ebn0_for_dbpsk,
    ebn0_for_noncoherent_fsk,
    get,
    table,
)
from overpass.link.presets import PRESETS
from overpass.observe import Station, find_passes, look_angles
from overpass.propagate.sgp4_wrapper import SGP4Propagator

STATION = Station.from_degrees("test site", 12.9716, 77.5946, 920.0, horizon=5.0)


@pytest.fixture
def iss(fixtures):
    elements = parse_tle_file((fixtures / "iss_2026.tle").read_text())[0]
    return SGP4Propagator(elements, warn_on_stale=False)


# --- required Eb/N0 -------------------------------------------------------

@pytest.mark.parametrize("ber,expected", [
    (1e-3, 6.79), (1e-4, 8.40), (1e-5, 9.59), (1e-6, 10.53), (1e-9, 12.55),
])
def test_bpsk_matches_the_textbook_curve(ber, expected):
    """The most-quoted numbers in digital communications."""
    assert ebn0_for_bpsk(ber) == pytest.approx(expected, abs=0.02)


def test_qpsk_needs_the_same_ebn0_as_bpsk():
    """Twice the bits in the same bandwidth, for free in Eb/N0 terms."""
    for ber in (1e-3, 1e-5, 1e-8):
        assert (get("QPSK").required_ebn0_db(ber)
                == pytest.approx(get("BPSK").required_ebn0_db(ber)))
    assert get("QPSK").bits_per_symbol == 2.0


def test_coherent_fsk_is_exactly_three_db_worse_than_bpsk():
    """Orthogonal rather than antipodal signalling: a factor of two in energy."""
    for ber in (1e-3, 1e-5, 1e-8):
        assert (ebn0_for_coherent_fsk(ber) - ebn0_for_bpsk(ber)
                == pytest.approx(10.0 * math.log10(2.0), abs=1e-9))


def test_noncoherent_costs_under_a_db_over_coherent_fsk():
    """The usual trade: envelope detection is much simpler and barely worse."""
    delta = ebn0_for_noncoherent_fsk(1e-5) - ebn0_for_coherent_fsk(1e-5)
    assert 0.5 < delta < 1.0


def test_dbpsk_costs_under_a_db_over_bpsk():
    assert 0.5 < ebn0_for_dbpsk(1e-5) - ebn0_for_bpsk(1e-5) < 1.0


def test_coding_gain_is_real_and_ordered():
    """More powerful codes need less Eb/N0, in the expected order."""
    uncoded = get("BPSK").required_ebn0_db(1e-5)
    viterbi = get("BPSK r=1/2 K=7 Viterbi (soft)").required_ebn0_db(1e-5)
    concatenated = get("BPSK RS(255,223) + r=1/2 K=7").required_ebn0_db(1e-5)
    turbo = get("BPSK turbo r=1/2").required_ebn0_db(1e-5)

    assert uncoded > viterbi > concatenated > turbo
    assert uncoded - viterbi == pytest.approx(5.1, abs=0.2)   # classic figure
    # Turbo at rate 1/2 sits within about 1.5 dB of the Shannon limit, which
    # for rate 1/2 binary signalling is 0.19 dB.
    assert turbo - 0.19 < 1.5


def test_unverified_schemes_refuse_to_produce_a_number():
    """CLAUDE.md: stub and ask rather than inventing a value."""
    with pytest.raises(UnverifiedModCod) as excinfo:
        get("AFSK1200 over FM (APRS)").required_ebn0_db(1e-5)
    message = str(excinfo.value)
    assert "SINAD" in message
    assert "datasheet" in message


def test_tabulated_schemes_refuse_to_interpolate_between_decades():
    """A coding waterfall is not linear in log-BER; do not pretend it is."""
    scheme = get("BPSK r=1/2 K=7 Viterbi (soft)")
    assert scheme.required_ebn0_db(1e-5) == 4.5
    with pytest.raises(ValueError, match="tabulated only"):
        scheme.required_ebn0_db(3e-6)


def test_every_scheme_cites_a_source():
    from overpass.link.modcod import ALL, LORA as lora
    for scheme in list(ALL.values()) + list(lora.values()):
        assert scheme.source, scheme.name
        assert len(scheme.source) > 10, scheme.name


def test_lora_is_specified_as_snr_not_ebn0():
    """Forcing LoRa into an Eb/N0 column would look tidy and mean nothing."""
    sf9 = LORA["SF9"]
    assert sf9.required_snr_db == -12.5
    # Datasheet bit rate for SF9, 125 kHz, CR 4/5.
    assert sf9.bit_rate_bps == pytest.approx(1758, abs=1)
    # C/N0 = SNR + 10log10(BW)
    assert sf9.required_cn0_dbhz == pytest.approx(-12.5 + 10 * math.log10(125e3),
                                                  abs=1e-9)
    # Every step up in spreading factor buys 2.5 dB of sensitivity, and costs
    # a factor of 2*SF/(SF+1) in rate -- just under a halving, because the
    # symbol carries one more bit as it gets twice as long.
    for sf in range(7, 12):
        assert (LORA[f"SF{sf}"].required_snr_db
                - LORA[f"SF{sf + 1}"].required_snr_db == pytest.approx(2.5))
        assert (LORA[f"SF{sf}"].bit_rate_bps / LORA[f"SF{sf + 1}"].bit_rate_bps
                == pytest.approx(2.0 * sf / (sf + 1), rel=1e-9))


def test_modcod_table_renders_with_sources():
    text = table(1e-5)
    assert "[Proakis]" in text and "[CCSDS]" in text and "[SX1276]" in text
    assert "UnverifiedModCod" in text     # the unverified rows say so


# --- free space -----------------------------------------------------------

@pytest.mark.parametrize("range_km,freq_ghz,expected", [
    (1000.0, 0.435, 145.22),
    (500.0, 2.4, 154.03),
    (35786.0, 12.0, 205.10),
    (1.0, 1.0, 92.45),          # the constant, by construction
])
def test_fspl_against_hand_computed_values(range_km, freq_ghz, expected):
    assert float(free_space_path_loss_db(range_km, freq_ghz)) == pytest.approx(
        expected, abs=0.02)


def test_fspl_doubling_range_costs_six_db():
    a = float(free_space_path_loss_db(500.0, 0.435))
    b = float(free_space_path_loss_db(1000.0, 0.435))
    assert b - a == pytest.approx(6.02, abs=0.01)


# --- atmosphere -----------------------------------------------------------

@pytest.mark.parametrize("freq_ghz,low,high", [
    (0.145, 0.001, 0.01),
    (0.435, 0.01, 0.03),
    (2.4, 0.02, 0.05),
    (10.0, 0.04, 0.08),
])
def test_zenith_gaseous_attenuation_is_small_and_rises_with_frequency(
        freq_ghz, low, high):
    value = zenith_gaseous_attenuation_db(freq_ghz)
    assert low < value < high


def test_gaseous_absorption_scales_with_air_mass():
    """The 1/sin(elevation) behaviour the spec asks for, near the zenith."""
    zenith = float(gaseous_attenuation_db(0.435, math.radians(90.0)))
    thirty = float(gaseous_attenuation_db(0.435, math.radians(30.0)))
    assert thirty / zenith == pytest.approx(2.0, rel=0.01)


def test_air_mass_stays_finite_at_the_horizon():
    """A flat atmosphere gives infinity at 0 degrees; a round one does not."""
    assert float(air_mass(0.0)) == pytest.approx(46.1, rel=0.05)
    assert float(air_mass(math.radians(90.0))) == pytest.approx(1.0, abs=1e-9)
    # ...and it still tracks the cosecant law where the cosecant law is valid.
    for el in (30.0, 45.0, 60.0):
        assert float(air_mass(math.radians(el))) == pytest.approx(
            1.0 / math.sin(math.radians(el)), rel=0.01)


def test_gaseous_model_refuses_to_extrapolate_past_its_validity():
    with pytest.raises(NotApplicable, match="22.235"):
        zenith_gaseous_attenuation_db(30.0)


def test_station_altitude_reduces_the_column():
    sea_level = zenith_gaseous_attenuation_db(2.4, station_altitude_km=0.0)
    up_high = zenith_gaseous_attenuation_db(2.4, station_altitude_km=2.0)
    assert up_high < sea_level


# --- rain -----------------------------------------------------------------

@pytest.mark.parametrize("freq_ghz", [0.145, 0.435, 1.2, 2.4, 5.8])
def test_rain_is_exactly_zero_below_ten_ghz(freq_ghz):
    """Not a small fudge. Zero, with a reason attached."""
    result = rain_attenuation_db(freq_ghz, math.radians(30.0))
    assert result.attenuation_db == 0.0
    assert result.applicable is False
    assert "negligible" in result.note
    assert "This is zero, not a small number" in result.note


def test_rain_above_ten_ghz_refuses_rather_than_guessing():
    with pytest.raises(UnverifiedCoefficients, match="P.838"):
        rain_attenuation_db(12.0, math.radians(30.0), rain_rate_mm_h=40.0)


# --- polarisation ---------------------------------------------------------

def test_linear_to_linear_loss_follows_cos_squared():
    for degrees, expected in ((0.0, 0.0), (30.0, 1.25), (45.0, 3.01),
                              (60.0, 6.02)):
        loss = polarisation_loss_db(Polarisation.LINEAR, Polarisation.LINEAR,
                                    mismatch_angle_rad=math.radians(degrees))
        assert loss == pytest.approx(expected, abs=0.01), degrees
    # Crossed: a null, capped rather than infinite so a budget stays printable.
    assert polarisation_loss_db(Polarisation.LINEAR, Polarisation.LINEAR,
                                mismatch_angle_rad=math.pi / 2) == 30.0


def test_circular_to_linear_is_three_db_at_every_angle():
    """The one case where a fixed 3 dB is the right answer."""
    for degrees in (0.0, 17.0, 45.0, 90.0, 137.0):
        assert polarisation_loss_db(
            Polarisation.RHCP, Polarisation.LINEAR,
            mismatch_angle_rad=math.radians(degrees)) == pytest.approx(3.01,
                                                                       abs=0.01)


def test_circular_to_circular_does_not_care_about_rotation():
    """Precisely why amateur LEO work uses circular polarisation."""
    for degrees in (0.0, 30.0, 90.0, 180.0, 275.0):
        assert polarisation_loss_db(
            Polarisation.RHCP, Polarisation.RHCP,
            mismatch_angle_rad=math.radians(degrees)) == pytest.approx(0.0,
                                                                       abs=1e-9)


def test_opposite_circular_senses_are_a_null():
    assert polarisation_loss_db(Polarisation.RHCP, Polarisation.LHCP) == 30.0


def test_imperfect_axial_ratios_cost_a_fraction_of_a_db():
    """Two 3 dB axial ratios, worst-case aligned: about half a dB."""
    loss = polarisation_loss_db(
        Polarisation.RHCP, Polarisation.RHCP,
        transmit_axial_ratio_db=3.0, receive_axial_ratio_db=3.0,
        mismatch_angle_rad=math.pi / 2)
    assert 0.3 < loss < 0.8


def test_faraday_rotation_scales_as_one_over_frequency_squared():
    """The reason this is a VHF/UHF problem and not a microwave one."""
    tec = 1e17
    at_145 = faraday_rotation_rad(145e6, tec)
    at_435 = faraday_rotation_rad(435e6, tec)
    assert at_145 / at_435 == pytest.approx((435.0 / 145.0) ** 2, rel=1e-9)
    # Magnitudes: tens of degrees at UHF, several turns at VHF.
    assert 20.0 < math.degrees(at_435) < 60.0
    assert 250.0 < math.degrees(at_145) < 450.0
    # And negligible by S-band.
    assert math.degrees(faraday_rotation_rad(2.4e9, tec)) < 3.0


def test_faraday_statistics_refuse_to_collapse_to_a_single_number():
    """The spec's complaint, tested: 3 dB at 145 MHz is a lie."""
    stats = faraday_polarisation_loss_statistics(145.9e6)
    assert stats.worst_db >= 20.0
    assert stats.p90_db > 8.0
    assert stats.rotation_range_deg[1] - stats.rotation_range_deg[0] > 360.0
    assert "circular" in stats.note

    # At S-band the same calculation is boring, which is the point.
    at_sband = faraday_polarisation_loss_statistics(2.4e9)
    assert at_sband.worst_db < 1.0


# --- pointing -------------------------------------------------------------

def test_pointing_loss_is_three_db_at_the_half_power_point():
    """12 x 0.25 = 3, by construction."""
    beamwidth = math.radians(4.0)
    assert float(pointing_loss_db(beamwidth / 2, beamwidth)) == pytest.approx(
        3.0, abs=1e-9)
    assert float(pointing_loss_db(0.0, beamwidth)) == 0.0


def test_pointing_loss_saturates_rather_than_extrapolating():
    """Past a beamwidth the parabolic approximation is meaningless."""
    beamwidth = math.radians(4.0)
    assert float(pointing_loss_db(math.radians(20.0), beamwidth)) == 12.0


def test_a_broad_yagi_forgives_what_a_dish_does_not():
    error = math.radians(1.0)
    yagi = float(pointing_loss_db(error, math.radians(35.0)))
    dish = float(pointing_loss_db(error, math.radians(1.7)))
    assert yagi < 0.02
    assert dish > 3.0


def test_beamwidth_from_gain_is_sane_for_a_dish():
    """27 dBi is roughly a 6 degree beam."""
    assert math.degrees(beamwidth_from_gain_rad(27.0)) == pytest.approx(6.4,
                                                                        abs=0.5)


# --- noise ----------------------------------------------------------------

def test_sky_temperature_dominates_at_vhf_and_vanishes_at_s_band():
    assert 250.0 < sky_temperature_k(145e6) < 450.0
    assert 10.0 < sky_temperature_k(435e6) < 30.0
    assert sky_temperature_k(2.4e9) < 5.0


def test_ground_spillover_rises_towards_the_horizon():
    assert (float(ground_spillover_fraction(0.0))
            > float(ground_spillover_fraction(math.radians(90.0))))


def test_masthead_preamp_beats_a_shack_preamp_by_several_db():
    """The cheapest few dB available to a UHF station, quantified."""
    antenna = Antenna("yagi", 13.0, Polarisation.RHCP)
    common = dict(antenna=antenna, feed_loss_db=3.0, lna_noise_figure_db=1.0,
                  lna_gain_db=20.0, backend_noise_figure_db=8.0)
    masthead = Receiver("masthead", lna_at_antenna=True, **common)
    shack = Receiver("shack", lna_at_antenna=False, **common)

    gt_masthead = masthead.g_over_t_dbk(435e6, math.radians(30.0))
    gt_shack = shack.g_over_t_dbk(435e6, math.radians(30.0))
    assert gt_masthead - gt_shack > 2.0
    assert (masthead.system_noise_temperature_k(435e6, math.radians(30.0))
            < shack.system_noise_temperature_k(435e6, math.radians(30.0)))


def test_feed_loss_is_counted_once_not_twice():
    """The classic double count, worth ~2 dB of imaginary margin.

    G/T uses the *antenna* gain; the feedline appears only in T_sys. So adding
    feed loss must degrade G/T by exactly its effect on T_sys, and not also by
    subtracting it from the gain.
    """
    antenna = Antenna("yagi", 13.0)
    lossless = Receiver("a", antenna=antenna, feed_loss_db=0.0,
                        lna_at_antenna=False)
    lossy = Receiver("b", antenna=antenna, feed_loss_db=3.0,
                     lna_at_antenna=False)

    elevation = math.radians(30.0)
    delta_gt = (lossless.g_over_t_dbk(435e6, elevation)
                - lossy.g_over_t_dbk(435e6, elevation))
    delta_t = (10 * math.log10(lossy.system_noise_temperature_k(435e6, elevation))
               - 10 * math.log10(
                   lossless.system_noise_temperature_k(435e6, elevation)))
    assert delta_gt == pytest.approx(delta_t, abs=1e-9)


def test_antenna_temperature_rises_at_low_elevation():
    receiver = Receiver("r", antenna=Antenna("yagi", 13.0))
    low = receiver.antenna_noise_temperature_k(435e6, math.radians(2.0))
    high = receiver.antenna_noise_temperature_k(435e6, math.radians(80.0))
    assert low > high
    assert high > sky_temperature_k(435e6)     # always some ground spillover


# --- the chain ------------------------------------------------------------

def test_hand_computed_worked_example():
    """Every stage written out longhand, then compared with the code.

    A 435.000 MHz downlink, deliberately round numbers throughout:

        Tx power            10 W               = +10.00 dBW
        Tx antenna                             = + 0.00 dBi
        Tx feed                                = - 0.00 dB
        EIRP                                   = +10.00 dBW

        FSPL at 1000 km     20log10(1000)      = + 60.00
                          + 20log10(0.435)     = -  7.23
                          + 92.45              = + 92.45   -> 145.22 dB

        Rx antenna                             = +20.00 dBi
        T_ant (supplied)    150 K
        Feed loss           0 dB, LNA NF 0 dB, backend NF 0 dB
          -> T_sys = 150 K -> 10log10(150)     =   21.76
        G/T = 20.00 - 21.76                    = -  1.76 dB/K

        C/N0 = 10.00 - 145.22 - 0 (atm, at zenith and negligible anyway)
                     - 0 (rain) - 0 (pol, circular pair)
                     - 0 (pointing) - 0 (implementation)
                     - 1.76 + 228.60           =   91.62 dB-Hz
        Eb/N0 at 1000 bit/s = 91.62 - 30.00    =   61.62 dB
        Margin against BPSK at 1e-5 (9.59 dB)  =   52.03 dB
    """
    circular = Polarisation.RHCP
    link = LinkBudget(
        transmitter=Transmitter("tx", power_w=10.0,
                                antenna=Antenna("iso", 0.0, circular),
                                feed_loss_db=0.0),
        receiver=Receiver("rx", antenna=Antenna("dish", 20.0, circular),
                          feed_loss_db=0.0, lna_noise_figure_db=0.0,
                          backend_noise_figure_db=0.0,
                          antenna_temperature_k=150.0),
        frequency_hz=435e6,
        bit_rate_bps=1000.0,
        modcod=get("BPSK"),
        implementation_loss_db=0.0)

    result = link.evaluate(1000.0, math.radians(90.0))

    assert result.eirp_dbw == pytest.approx(10.00, abs=0.01)
    assert result.fspl_db == pytest.approx(145.22, abs=0.02)
    assert result.system_noise_temperature_k == pytest.approx(150.0, abs=0.01)
    assert result.g_over_t_dbk == pytest.approx(-1.76, abs=0.02)
    # The only non-zero loss at zenith is gaseous absorption, ~0.017 dB.
    assert result.cn0_dbhz == pytest.approx(91.62, abs=0.05)
    assert result.ebn0_db == pytest.approx(61.62, abs=0.05)
    assert result.required_ebn0_db == pytest.approx(9.59, abs=0.02)
    assert result.margin_db == pytest.approx(52.03, abs=0.06)
    assert result.closes


def test_budget_lines_sum_to_the_margin():
    """The table must be arithmetic, not a decorated summary."""
    link = PRESETS["uhf-9k6"]()
    result = link.evaluate(800.0, math.radians(25.0))
    by_label = {line.label: line for line in result.lines}

    running = sum(by_label[label].signed for label in (
        "Tx power", "Tx antenna gain", "Tx feed loss", "Free space path loss",
        "Gaseous absorption", "Rain", "Polarisation mismatch", "Pointing",
        "Implementation", "G/T", "Boltzmann"))
    assert running == pytest.approx(result.cn0_dbhz, abs=1e-9)

    assert (result.cn0_dbhz + by_label["Bit rate"].signed
            == pytest.approx(result.ebn0_db, abs=1e-9))
    assert (result.ebn0_db - by_label["Required Eb/N0"].value
            == pytest.approx(result.margin_db, abs=1e-9))


def test_table_shows_units_and_keeps_the_sign_of_g_over_t():
    """G/T is usually negative; a table that hides that is misleading."""
    result = PRESETS["uhf-9k6"]().evaluate(800.0, math.radians(25.0))
    text = result.table()
    assert "dBW/K/Hz" in text and "dB/K" in text and " K " in text
    g_over_t_row = [row for row in text.splitlines() if row.startswith("G/T")][0]
    assert result.g_over_t_dbk < 0.0
    assert "-" in g_over_t_row


def test_doubling_the_bit_rate_costs_three_db():
    base = PRESETS["uhf-9k6"]()
    faster = LinkBudget(**{**base.__dict__,
                           "bit_rate_bps": base.bit_rate_bps * 2})
    a = base.evaluate(700.0, math.radians(30.0)).margin_db
    b = faster.evaluate(700.0, math.radians(30.0)).margin_db
    assert a - b == pytest.approx(3.01, abs=0.01)


def test_max_bit_rate_is_consistent_with_the_margin():
    link = PRESETS["uhf-9k6"]()
    rate = link.max_bit_rate_bps(700.0, math.radians(30.0))
    at_that_rate = LinkBudget(**{**link.__dict__, "bit_rate_bps": rate})
    assert at_that_rate.evaluate(700.0, math.radians(30.0)).margin_db == \
        pytest.approx(0.0, abs=1e-9)


def test_margin_falls_with_range_and_with_low_elevation():
    link = PRESETS["uhf-9k6"]()
    near = link.evaluate(500.0, math.radians(60.0)).margin_db
    far = link.evaluate(2000.0, math.radians(5.0)).margin_db
    assert near - far > 10.0


def test_budget_needs_a_required_ebn0_from_somewhere():
    link = LinkBudget(
        transmitter=Transmitter("tx", 1.0, Antenna("a", 0.0)),
        receiver=Receiver("rx", Antenna("b", 10.0)),
        frequency_hz=435e6, bit_rate_bps=9600.0, modcod=None)
    with pytest.raises(ValueError, match="cannot produce a margin"):
        link.evaluate(1000.0, math.radians(30.0))


def test_explicit_required_ebn0_overrides_the_table():
    link = LinkBudget(
        transmitter=Transmitter("tx", 1.0, Antenna("a", 0.0)),
        receiver=Receiver("rx", Antenna("b", 10.0)),
        frequency_hz=435e6, bit_rate_bps=9600.0,
        modcod=get("BPSK"), required_ebn0_db=7.0)
    result = link.evaluate(1000.0, math.radians(30.0))
    assert result.required_ebn0_db == 7.0
    assert "supplied explicitly" in [line.note for line in result.lines
                                     if line.label == "Required Eb/N0"][0]


# --- polarisation inside the budget ---------------------------------------

def test_a_circular_ground_antenna_is_charged_a_flat_three_db():
    link = PRESETS["uhf-9k6"]()
    losses = [link.polarisation_loss(math.radians(el))[0]
              for el in (5.0, 30.0, 80.0)]
    assert all(abs(loss - losses[0]) < 1e-9 for loss in losses)
    assert 1.5 < losses[0] < 3.1        # 3 dB softened by a 2 dB axial ratio
    assert "Faraday" in link.polarisation_loss(math.radians(30.0))[1]


def test_a_linear_ground_antenna_is_charged_the_faraday_rotation():
    link = PRESETS["uhf-9k6-linear"]()
    loss, note = link.polarisation_loss(math.radians(30.0))
    assert "NOT A CONSTANT" in note
    # And the loss genuinely varies with TEC, unlike the circular case.
    quiet = LinkBudget(**{**link.__dict__, "tec_electrons_m2": 2e16})
    active = LinkBudget(**{**link.__dict__, "tec_electrons_m2": 4e17})
    assert abs(quiet.polarisation_loss(math.radians(30.0))[0]
               - active.polarisation_loss(math.radians(30.0))[0]) > 1.0


# --- sweeping across a pass -----------------------------------------------

@pytest.fixture
def best_pass(iss):
    passes = find_passes(iss, STATION, iss.elements.epoch,
                         iss.elements.epoch + timedelta(days=1), twilight=None)
    return max(passes, key=lambda p: p.max_elevation.elevation_deg)


def test_sweep_produces_a_curve_not_a_number(iss, best_pass):
    profile = sweep_pass(PRESETS["uhf-9k6"](), iss, STATION, best_pass,
                         samples=61)
    assert len(profile.times) == 61
    assert profile.margin_db.shape == (61,)
    # Margin peaks near closest approach, not at the edges.
    peak = int(np.argmax(profile.margin_db))
    assert 20 < peak < 40
    assert profile.margin_db[peak] > profile.margin_db[0]
    assert profile.margin_db[peak] > profile.margin_db[-1]


def test_sweep_reports_usable_windows(iss, best_pass):
    profile = sweep_pass(PRESETS["uhf-9k6"](), iss, STATION, best_pass,
                         samples=61)
    assert profile.usable_windows
    assert 0.0 < profile.usable_fraction <= 1.0
    for start, end in profile.usable_windows:
        assert start < end
        assert best_pass.aos.time <= start and end <= best_pass.los.time


def test_a_demanding_threshold_shrinks_the_usable_window(iss, best_pass):
    link = PRESETS["uhf-9k6"]()
    generous = sweep_pass(link, iss, STATION, best_pass, samples=81,
                          threshold_db=0.0)
    strict = sweep_pass(link, iss, STATION, best_pass, samples=81,
                        threshold_db=generous.best_margin_db - 3.0)
    assert strict.usable_seconds < generous.usable_seconds
    assert strict.usable_windows


def test_faraday_nulls_split_the_usable_window(iss, best_pass):
    """The headline demonstration: linear polarisation is worse *and* higher.

    The linear ground antenna has 1.5 dB more gain, so its peak margin is
    better. It is still the wrong choice, because Faraday rotation drives it
    through nulls partway through the pass and breaks one contact into three.
    A budget charging a flat 3 dB for polarisation would rank these the wrong
    way round.
    """
    circular = sweep_pass(PRESETS["uhf-9k6"](), iss, STATION, best_pass,
                          samples=241)
    linear = sweep_pass(PRESETS["uhf-9k6-linear"](), iss, STATION, best_pass,
                        samples=241)

    assert linear.best_margin_db > circular.best_margin_db
    assert float(np.min(linear.margin_db)) < float(np.min(circular.margin_db))
    assert len(linear.usable_windows) > len(circular.usable_windows)
    assert circular.usable_fraction > linear.usable_fraction


def test_a_link_that_never_closes_says_so(iss, best_pass):
    hopeless = LinkBudget(**{**PRESETS["uhf-9k6"]().__dict__,
                             "bit_rate_bps": 5e8})
    profile = sweep_pass(hopeless, iss, STATION, best_pass, samples=41)
    assert profile.usable_windows == ()
    assert profile.usable_fraction == 0.0
    assert "never closes" in profile.summary()


# --- Doppler --------------------------------------------------------------

def test_doppler_sign_convention():
    """Approaching is a positive shift: the signal arrives high."""
    approaching = doppler_shift_hz(435e6, -7.0)
    receding = doppler_shift_hz(435e6, +7.0)
    assert approaching > 0.0 and receding < 0.0
    assert approaching == pytest.approx(-receding)
    assert tuning_frequency_hz(435e6, -7.0) > 435e6


def test_two_way_doppler_is_twice_the_one_way():
    assert doppler_shift_two_way_hz(435e6, 5.0) == pytest.approx(
        2.0 * doppler_shift_hz(435e6, 5.0))


def test_doppler_magnitudes_match_the_rules_of_thumb(iss, best_pass):
    """+/- 3.4 kHz at VHF, +/- 10 kHz at UHF, +/- 56 kHz at S-band."""
    span = (best_pass.los.time - best_pass.aos.time).total_seconds()
    times = [best_pass.aos.time + timedelta(seconds=span * i / 200)
             for i in range(201)]
    angles = look_angles(iss.at_many(times), STATION)

    for frequency, expected_khz in ((145.9e6, 3.3), (435.5e6, 9.9), (2.4e9, 54.5)):
        curve = doppler_curve(angles, frequency)
        assert curve.max_shift_hz / 1e3 == pytest.approx(expected_khz, rel=0.15)
        assert curve.min_shift_hz / 1e3 == pytest.approx(-expected_khz, rel=0.15)


def test_doppler_crosses_zero_at_closest_approach(iss, best_pass):
    span = (best_pass.los.time - best_pass.aos.time).total_seconds()
    times = [best_pass.aos.time + timedelta(seconds=span * i / 400)
             for i in range(401)]
    curve = doppler_curve(look_angles(iss.at_many(times), STATION), 435.5e6)
    crossing = curve.zero_crossing
    assert crossing is not None
    # The pass finder's TCA comes from an optimisation on the range; the
    # Doppler zero is the same instant found a completely different way.
    assert abs((crossing - best_pass.tca.time).total_seconds()) < 2.0


def test_doppler_is_steepest_at_closest_approach(iss, best_pass):
    span = (best_pass.los.time - best_pass.aos.time).total_seconds()
    times = [best_pass.aos.time + timedelta(seconds=span * i / 200)
             for i in range(201)]
    curve = doppler_curve(look_angles(iss.at_many(times), STATION), 435.5e6)
    steepest = int(np.argmax(np.abs(curve.rate_hz_s)))
    assert abs((curve.times[steepest] - best_pass.tca.time).total_seconds()) < 20.0


def test_channel_verdict_says_whether_tracking_is_needed(iss, best_pass):
    span = (best_pass.los.time - best_pass.aos.time).total_seconds()
    times = [best_pass.aos.time + timedelta(seconds=span * i / 100)
             for i in range(101)]
    angles = look_angles(iss.at_many(times), STATION)

    assert "no tracking needed" in doppler_curve(
        angles, 145.9e6).channel_verdict(15e3)
    assert "must track" in doppler_curve(
        angles, 435.5e6).channel_verdict(15e3)


# --- presets --------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(PRESETS))
def test_every_preset_evaluates(name):
    link = PRESETS[name]()
    result = link.evaluate(600.0, math.radians(30.0))
    assert math.isfinite(result.margin_db)
    assert result.table()


def test_the_balloon_link_closes_at_the_radio_horizon():
    """From 30 km the horizon is ~725 km away; SF9 should still work there."""
    link = PRESETS["balloon-lora"]()
    horizon = STATION.radio_horizon_km(30.0)
    result = link.evaluate(horizon, math.radians(1.0))
    assert result.closes, result.table()


def test_s_band_is_pointing_limited_where_uhf_is_not():
    """The trade inverts with frequency, and the presets should show it.

    At UHF a 5-degree tracking error in a 35-degree beam costs a quarter of a
    dB and nobody rotates anything carefully. At S-band the same dish gain
    gives a 6-degree beam, so the same 5-degree error would cost 8 dB and the
    antenna has to be tracked. Comparing the presets at a common error is the
    honest way to say that -- comparing them at their own tracking errors just
    says that the S-band preset assumes a better rotator.
    """
    uhf = PRESETS["uhf-9k6"]().receiver.antenna
    sband = PRESETS["s-band"]().receiver.antenna

    assert sband.beamwidth_rad < uhf.beamwidth_rad / 4.0

    common_error = math.radians(5.0)
    assert float(pointing_loss_db(common_error, uhf.beamwidth_rad)) < 0.5
    assert float(pointing_loss_db(common_error, sband.beamwidth_rad)) > 5.0


def test_sky_noise_matters_at_vhf_and_receiver_noise_at_s_band():
    """The other half of the same inversion.

    At 145 MHz the galactic background is ~330 K, so halving the receiver's
    noise figure barely moves the system temperature. At 2.4 GHz the sky
    contributes almost nothing and the receiver dominates completely.
    """
    antenna = Antenna("a", 13.0)
    quiet = Receiver("quiet", antenna=antenna, feed_loss_db=0.0,
                     lna_noise_figure_db=0.5, lna_at_antenna=True)
    noisy = Receiver("noisy", antenna=antenna, feed_loss_db=0.0,
                     lna_noise_figure_db=2.0, lna_at_antenna=True)
    elevation = math.radians(45.0)

    def penalty(frequency):
        return (noisy.g_over_t_dbk(frequency, elevation)
                - quiet.g_over_t_dbk(frequency, elevation))

    # At 145 MHz the sky contributes ~330 K, so quadrupling the amplifier's
    # own noise temperature (35 K to 170 K) costs only 1.3 dB. At 2.4 GHz the
    # sky contributes 3 K and the same change costs 3.4 dB.
    #
    # It would be 6.6 dB if the sky were the only other contributor. It is not:
    # at S-band with this default broad-beam spillover model, warm ground in
    # the sidelobes becomes the floor instead. That is a real effect and a real
    # design consequence -- once the amplifier is quiet enough, the next thing
    # worth fixing is what the antenna can see, not what is in front of it.
    assert abs(penalty(145e6)) < 1.5
    assert abs(penalty(2.4e9)) > 3.0
    assert abs(penalty(2.4e9)) > 2.0 * abs(penalty(145e6))
