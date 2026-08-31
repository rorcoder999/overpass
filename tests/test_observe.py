"""Observation geometry: look angles, horizon masks, pass finding, illumination.

The load-bearing tests here are the skyfield comparisons. Skyfield computes
look angles and pass events through an entirely separate frame stack, so
agreement to milli-degrees and to milliseconds means the topocentric geometry
and the root-finding are both right. Everything else in this file is either a
property that must hold by construction or a demonstration of the specific
failure mode a design decision exists to prevent.
"""

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from overpass.ingest.tle import parse_tle_file
from overpass.observe.illumination import (
    Shadow,
    Twilight,
    illumination,
    shadow_state,
    solar_elevation,
    sun_position_teme,
)
from overpass.observe.lookangles import azimuth_to_compass, look_angles
from overpass.observe.passes import PassFinder, find_passes, format_pass_table
from overpass.observe.station import AzimuthMask, FlatHorizon, Station
from overpass.propagate.frames import EOP, WGS84_A_KM, teme_to_itrf
from overpass.propagate.sgp4_wrapper import SGP4Propagator

# A fixed station for the comparisons. Not anybody's real site; the club's
# actual coordinates go in a config file, and nothing here depends on them.
TEST_STATION = Station.from_degrees("test site", 12.9716, 77.5946, 920.0,
                                    horizon=10.0)


@pytest.fixture
def iss(fixtures):
    elements = parse_tle_file((fixtures / "iss.tle").read_text())[0]
    return SGP4Propagator(elements, warn_on_stale=False)


@pytest.fixture
def iss_2026(fixtures):
    """Current ISS elements, frozen 2026-08-30. See fixtures/README.md."""
    elements = parse_tle_file((fixtures / "iss_2026.tle").read_text())[0]
    return SGP4Propagator(elements, warn_on_stale=False)


@pytest.fixture
def skyfield_pair(fixtures):
    """The same object as a skyfield EarthSatellite, plus a timescale."""
    from sgp4.api import Satrec
    from skyfield.api import EarthSatellite, load

    ts = load.timescale()
    line1, line2 = (fixtures / "iss.tle").read_text().splitlines()[1:3]
    return EarthSatellite.from_satrec(Satrec.twoline2rv(line1, line2), ts), ts


def _skyfield_topos(station):
    from skyfield.api import wgs84
    return wgs84.latlon(station.latitude_deg, station.longitude_deg,
                        elevation_m=station.altitude_m)


# --- station and geometry --------------------------------------------------

def test_station_ecef_is_on_the_ellipsoid():
    sea_level = Station.from_degrees("s", 45.0, 30.0, 0.0)
    r = np.linalg.norm(sea_level.ecef_km)
    # Between the polar and equatorial radii, and not equal to either.
    assert 6356.0 < r < WGS84_A_KM


def test_sez_matrix_is_orthonormal_and_points_the_right_way():
    m = TEST_STATION.sez_matrix
    assert np.allclose(m @ m.T, np.eye(3), atol=1e-14)
    # Zenith at the station must point away from the geocentre.
    zenith = m[2]
    assert float(zenith @ TEST_STATION.ecef_km) > 0.0
    # East is horizontal: no z component anywhere on Earth.
    assert m[1][2] == pytest.approx(0.0, abs=1e-15)


def test_look_angles_refuse_a_bare_array(iss):
    with pytest.raises(TypeError):
        look_angles(np.zeros((1, 3)), TEST_STATION)


def test_look_angles_accept_either_end_of_the_frame_chain(iss):
    when = iss.elements.epoch + timedelta(minutes=45)
    state = iss.at(when)
    from_teme = look_angles(state, TEST_STATION)
    from_itrf = look_angles(teme_to_itrf(state), TEST_STATION)
    assert float(from_teme.elevation[0]) == pytest.approx(
        float(from_itrf.elevation[0]), abs=1e-15)


def test_azimuth_convention_is_north_through_east():
    """A target due east of the station must read 90 degrees, not 270."""
    station = Station.from_degrees("equator", 0.0, 0.0, 0.0)
    from overpass.propagate.frames import ITRFState, geodetic_to_ecef

    # A point directly above (0 N, 10 E) is due east of a station at (0, 0).
    target = geodetic_to_ecef(0.0, math.radians(10.0), 500.0)
    state = ITRFState.single(datetime(2024, 1, 1, tzinfo=timezone.utc),
                             target[0], np.zeros(3))
    angles = look_angles(state, station)
    assert float(angles.azimuth_deg[0]) == pytest.approx(90.0, abs=1e-9)

    # And a point above (10 N, 0 E) is due north.
    target = geodetic_to_ecef(math.radians(10.0), 0.0, 500.0)
    state = ITRFState.single(datetime(2024, 1, 1, tzinfo=timezone.utc),
                             target[0], np.zeros(3))
    assert float(look_angles(state, station).azimuth_deg[0]) == pytest.approx(
        0.0, abs=1e-9)


def test_look_angles_match_skyfield(iss, skyfield_pair):
    """Independent topocentric stack, same answers."""
    satellite, ts = skyfield_pair
    topos = _skyfield_topos(TEST_STATION)

    epoch = iss.elements.epoch
    times = [epoch + timedelta(minutes=m) for m in range(0, 300, 3)]
    ours = look_angles(iss.at_many(times), TEST_STATION)

    for i, when in enumerate(times):
        t = ts.from_datetime(when)
        alt, az, distance = (satellite - topos).at(t).altaz()
        # Skyfield uses real DUT1; we default it to zero. The resulting
        # difference is bounded by the same 13.5 arcsecond budget as the
        # sub-point, which at these ranges is a few milli-degrees of azimuth.
        assert float(ours.elevation_deg[i]) == pytest.approx(
            alt.degrees, abs=5e-3), when
        # 0.9 s of DUT1 carries the station up to 0.42 km along its parallel,
        # which is a slant-range difference of the same order.
        assert float(ours.range_km[i]) == pytest.approx(
            distance.km, abs=0.5), when
        d_az = (float(ours.azimuth_deg[i]) - az.degrees + 180.0) % 360.0 - 180.0
        assert abs(d_az) < 2e-2, f"{when}: azimuth off by {d_az:.4f} deg"


def test_look_angles_match_skyfield_exactly_with_the_same_ut1(iss, skyfield_pair):
    """As with the sub-point: supply DUT1 and the residual collapses."""
    satellite, ts = skyfield_pair
    topos = _skyfield_topos(TEST_STATION)
    epoch = iss.elements.epoch

    for m in (0, 17, 44, 120):
        when = epoch + timedelta(minutes=m)
        t = ts.from_datetime(when)
        ours = look_angles(iss.at(when), TEST_STATION, eop=EOP(dut1=t.dut1))
        alt, az, distance = (satellite - topos).at(t).altaz()
        assert float(ours.elevation_deg[0]) == pytest.approx(alt.degrees, abs=2e-6)
        assert float(ours.range_km[0]) == pytest.approx(distance.km, abs=1e-4)


def test_range_rate_matches_the_numerical_derivative_of_range(iss):
    """Catches the classic inertial-velocity mistake.

    Using the TEME velocity instead of the Earth-fixed one leaves out
    ``-omega x r`` and puts the range rate out by hundreds of m/s. The finite
    difference cannot be fooled by that.
    """
    when = iss.elements.epoch + timedelta(minutes=45)
    dt = 0.5
    a = look_angles(iss.at(when - timedelta(seconds=dt)), TEST_STATION)
    b = look_angles(iss.at(when + timedelta(seconds=dt)), TEST_STATION)
    mid = look_angles(iss.at(when), TEST_STATION)

    numerical = (float(b.range_km[0]) - float(a.range_km[0])) / (2 * dt)
    assert float(mid.range_rate_km_s[0]) == pytest.approx(numerical, abs=1e-4)


def test_doppler_sign_is_high_then_low(iss):
    """Approaching gives a positive shift. Every operator expects this."""
    approaching = look_angles(iss.at(iss.elements.epoch), TEST_STATION)
    shift = approaching.doppler_hz(435e6)
    assert np.sign(shift[0]) == -np.sign(approaching.range_rate_km_s[0])
    # 435 MHz from LEO is roughly +/- 10 kHz at the extremes.
    assert abs(float(shift[0])) < 15e3


@pytest.mark.parametrize("deg,expected", [
    (0.0, "N"), (45.0, "NE"), (90.0, "E"), (180.0, "S"),
    (270.0, "W"), (359.0, "N"), (22.5, "NNE"),
])
def test_compass_names(deg, expected):
    assert azimuth_to_compass(math.radians(deg)) == expected


# --- horizon masks ---------------------------------------------------------

def test_flat_horizon_is_the_special_case_it_claims_to_be():
    mask = FlatHorizon.from_degrees(10.0)
    az = np.linspace(0.0, 2 * math.pi, 37)
    assert np.allclose(np.rad2deg(mask.elevation_at(az)), 10.0)
    assert mask.minimum_elevation == mask.maximum_elevation


def test_azimuth_mask_interpolates_and_wraps_across_north():
    """A mask surveyed at intervals must not have a seam at due north."""
    mask = AzimuthMask.from_pairs([(0.0, 20.0), (90.0, 5.0),
                                   (180.0, 5.0), (270.0, 35.0)])
    assert math.degrees(float(mask.elevation_at(math.radians(0.0)))) == \
        pytest.approx(20.0)
    assert math.degrees(float(mask.elevation_at(math.radians(45.0)))) == \
        pytest.approx(12.5)
    # Halfway between 270 and 360: interpolating the long way round would give
    # something between 35 and 5 instead of between 35 and 20.
    assert math.degrees(float(mask.elevation_at(math.radians(315.0)))) == \
        pytest.approx(27.5)
    # And the wrap is continuous, not a step.
    just_under = float(mask.elevation_at(math.radians(359.999)))
    just_over = float(mask.elevation_at(math.radians(0.001)))
    assert abs(just_under - just_over) < 1e-4


def test_azimuth_mask_survey_file_round_trips(tmp_path):
    survey = tmp_path / "roofline.txt"
    survey.write_text(
        "# surveyed 2026-08-30 with a phone clinometer\n"
        "# azimuth, elevation (degrees)\n"
        "0, 18.0\n"
        "\n"
        "90 4.5\n"
        "180,   3.0   # clear to the south\n"
        "270 31.0     # the water tank\n")
    mask = AzimuthMask.from_file(survey)
    assert len(mask.azimuths) == 4
    az, el = mask.worst_direction_deg()
    assert (az, el) == pytest.approx((270.0, 31.0))


def test_malformed_survey_file_names_the_line(tmp_path):
    survey = tmp_path / "bad.txt"
    survey.write_text("0 10\n90 not-a-number\n")
    with pytest.raises(ValueError, match="bad.txt:2"):
        AzimuthMask.from_file(survey)


def test_mask_needs_at_least_two_points():
    with pytest.raises(ValueError, match="FlatHorizon"):
        AzimuthMask.from_pairs([(0.0, 10.0)])


def test_clearance_is_the_root_finding_function():
    mask = AzimuthMask.from_pairs([(0.0, 10.0), (180.0, 30.0)])
    az = math.radians(0.0)
    assert float(mask.clearance(az, math.radians(15.0))) > 0.0
    assert float(mask.clearance(az, math.radians(5.0))) < 0.0
    assert float(mask.clearance(az, math.radians(10.0))) == pytest.approx(0.0)


# --- pass finding ----------------------------------------------------------

def _skyfield_events(satellite, ts, station, start, stop, min_elevation_deg):
    topos = _skyfield_topos(station)
    t, events = satellite.find_events(topos, ts.from_datetime(start),
                                      ts.from_datetime(stop),
                                      altitude_degrees=min_elevation_deg)
    out = []
    current = {}
    for ti, event in zip(t, events):
        when = ti.utc_datetime()
        if event == 0:
            current = {"aos": when}
        elif event == 1 and current:
            current["max"] = when
        elif event == 2 and current.get("aos") and current.get("max"):
            current["los"] = when
            out.append(current)
            current = {}
    return out


def test_pass_events_match_skyfield(iss, skyfield_pair):
    """Tier 2 validation, against an independent pass finder.

    Skyfield brackets and then refines with its own scheme, so agreement here
    exercises the frames, the topocentric geometry and the root-finding
    together. Sub-second agreement is the assertion the whole root-finding
    design exists to make possible.
    """
    satellite, ts = skyfield_pair
    start = iss.elements.epoch
    stop = start + timedelta(days=3)

    theirs = _skyfield_events(satellite, ts, TEST_STATION, start, stop, 10.0)
    ours = [p for p in find_passes(iss, TEST_STATION, start, stop, twilight=None)
            if not (p.partial_start or p.partial_end)]

    assert len(theirs) >= 8, "not enough passes in the comparison window"
    assert len(ours) == len(theirs), (
        f"found {len(ours)} passes, skyfield found {len(theirs)}")

    worst_aos = worst_los = worst_el = 0.0
    for mine, ref in zip(ours, theirs):
        d_aos = abs((mine.aos.time - ref["aos"]).total_seconds())
        d_los = abs((mine.los.time - ref["los"]).total_seconds())
        d_peak = abs((mine.max_elevation.time - ref["max"]).total_seconds())
        worst_aos = max(worst_aos, d_aos)
        worst_los = max(worst_los, d_los)

        # DUT1 alone accounts for up to ~0.9 s of pass timing, and skyfield
        # applies it while we do not, so 1 second is the honest bound.
        assert d_aos < 1.0, f"AOS off by {d_aos:.3f} s"
        assert d_los < 1.0, f"LOS off by {d_los:.3f} s"
        assert d_peak < 2.0, f"peak time off by {d_peak:.3f} s"

        topos = _skyfield_topos(TEST_STATION)
        alt, _, _ = (satellite - topos).at(
            ts.from_datetime(mine.max_elevation.time)).altaz()
        d_el = abs(mine.max_elevation.elevation_deg - alt.degrees)
        worst_el = max(worst_el, d_el)
        # Same DUT1 budget again: displacing the station by 0.4 km tilts the
        # line of sight by a couple of hundredths of a degree at LEO range.
        assert d_el < 0.03, f"max elevation off by {d_el:.4f} deg"

    print(f"\n{len(ours)} passes: worst AOS {worst_aos:.3f} s, "
          f"worst LOS {worst_los:.3f} s, worst max-el {worst_el:.4f} deg")


def test_aos_and_los_land_exactly_on_the_mask(iss):
    """Root-finding, not sampling: the crossing is where clearance is zero."""
    start = iss.elements.epoch
    passes = find_passes(iss, TEST_STATION, start, start + timedelta(days=1),
                         twilight=None)
    finder = PassFinder(iss, TEST_STATION)
    for p in passes:
        if p.partial_start or p.partial_end:
            continue
        for point in (p.aos, p.los):
            clearance = float(finder.look_at(point.time).clearance[0])
            # 1e-3 s of Brent tolerance is about 1e-5 degrees of elevation.
            assert abs(math.degrees(clearance)) < 1e-4


def test_coarse_sampling_alone_would_misplace_aos(iss):
    """Quantify what the root-finding buys, rather than asserting it in prose."""
    start = iss.elements.epoch
    stop = start + timedelta(days=1)
    refined = find_passes(iss, TEST_STATION, start, stop, twilight=None)

    # What a naive 30-second sampler would have reported: the first sample
    # above the mask.
    step = 30.0
    grid = [start + timedelta(seconds=i * step)
            for i in range(int((stop - start).total_seconds() / step) + 1)]
    coarse = look_angles(iss.at_many(grid), TEST_STATION)
    above = np.nonzero(coarse.is_visible)[0]
    first_sampled = grid[int(above[0])]

    sampled_error = abs((first_sampled - refined[0].aos.time).total_seconds())
    assert sampled_error > 1.0, "pick a case where sampling actually differs"
    assert sampled_error <= step


def test_short_low_passes_are_not_missed(iss):
    """The failure mode that motivates bracketing rather than thresholding.

    With a low mask there are marginal passes lasting a couple of minutes. They
    must appear, and their duration must be positive and sane.
    """
    low_station = Station.from_degrees("low horizon", 12.9716, 77.5946, 920.0,
                                       horizon=0.5)
    start = iss.elements.epoch
    passes = find_passes(iss, low_station, start, start + timedelta(days=2),
                         twilight=None)
    durations = [p.duration_s for p in passes]
    assert min(durations) > 0.0
    assert any(d < 240.0 for d in durations), "expected at least one short pass"
    assert all(p.max_elevation.elevation_deg >= 0.5 for p in passes)


def test_passes_are_ordered_and_do_not_overlap(iss):
    start = iss.elements.epoch
    passes = find_passes(iss, TEST_STATION, start, start + timedelta(days=3),
                         twilight=None)
    for previous, current in zip(passes, passes[1:]):
        assert previous.los.time < current.aos.time
    for p in passes:
        assert p.aos.time < p.max_elevation.time < p.los.time


def test_partial_passes_at_the_search_boundary_are_flagged(iss):
    """A window clipped by the search interval is not a real AOS."""
    full = find_passes(iss, TEST_STATION, iss.elements.epoch,
                       iss.elements.epoch + timedelta(days=1), twilight=None)
    target = full[0]
    # Start the search in the middle of a known pass.
    mid = target.aos.time + (target.los.time - target.aos.time) / 2
    clipped = find_passes(iss, TEST_STATION, mid, mid + timedelta(hours=3),
                          twilight=None)
    assert clipped[0].partial_start is True
    assert clipped[0].aos.time == mid
    assert not clipped[-1].partial_start or len(clipped) == 1


def test_an_obstruction_splits_one_pass_into_grouped_windows(iss):
    """The reason the mask is azimuth-dependent, demonstrated end to end.

    A tall obstruction over part of the sky turns a single physical pass into
    two observing windows. Both must be reported -- the operator genuinely
    loses the signal in between -- and both must be tagged as one pass, so the
    display can say "behind the water tank" rather than "two passes".

    The wall is built from the pass's own geometry rather than guessed at, so
    the test cannot silently stop exercising the split when the fixture epoch
    changes.
    """
    start = iss.elements.epoch
    stop = start + timedelta(days=1)

    clear = Station.from_degrees("clear", 12.9716, 77.5946, 920.0, horizon=3.0)
    reference = find_passes(iss, clear, start, stop, twilight=None)
    best = max(reference, key=lambda p: p.max_elevation.elevation_deg)

    # Sample the pass and pick the azimuth band it sweeps through the middle
    # third of the window; unwrapping first so a pass crossing due north does
    # not produce a nonsense band.
    span = (best.los.time - best.aos.time).total_seconds()
    times = [best.aos.time + timedelta(seconds=span * f / 200.0)
             for f in range(201)]
    track = look_angles(iss.at_many(times), clear)
    unwrapped = np.rad2deg(np.unwrap(track.azimuth))
    lo_i, hi_i = int(0.35 * 200), int(0.65 * 200)
    band = sorted((unwrapped[lo_i], unwrapped[hi_i]))
    wall_deg = float(np.max(track.elevation_deg[lo_i:hi_i + 1])) + 2.0

    blocked = Station.from_degrees(
        "blocked", 12.9716, 77.5946, 920.0,
        horizon=AzimuthMask.from_pairs([
            ((band[0] - 30.0) % 360.0, 3.0),
            ((band[0] - 2.0) % 360.0, 3.0),
            (band[0] % 360.0, wall_deg),
            (band[1] % 360.0, wall_deg),
            ((band[1] + 2.0) % 360.0, 3.0),
            ((band[1] + 30.0) % 360.0, 3.0),
        ]))

    split = find_passes(iss, blocked,
                        best.aos.time - timedelta(minutes=2),
                        best.los.time + timedelta(minutes=2),
                        twilight=None)

    assert len(split) == 2, [p.summary() for p in split]
    assert split[0].los.time < split[1].aos.time
    # One physical pass: same group, and the satellite stayed above the
    # geometric horizon throughout the gap.
    assert split[0].group == split[1].group == 0
    assert all(p.mask_limited for p in split)

    midpoint = split[0].los.time + (split[1].aos.time - split[0].los.time) / 2
    blocked_look = look_angles(iss.at(midpoint), blocked)
    assert float(blocked_look.elevation_deg[0]) > 0.0     # still up...
    assert not bool(blocked_look.is_visible[0])           # ...but behind the wall


def test_pass_table_renders(iss):
    start = iss.elements.epoch
    passes = find_passes(iss, TEST_STATION, start, start + timedelta(days=1))
    text = format_pass_table(passes)
    assert "AOS (UTC)" in text
    assert len(text.splitlines()) == len(passes) + 2
    assert format_pass_table([]) == "no passes"


# --- illumination ----------------------------------------------------------

def test_sun_position_is_one_au_away_and_on_the_ecliptic():
    times = [datetime(2024, m, 15, 12, tzinfo=timezone.utc) for m in range(1, 13)]
    sun = sun_position_teme(times)
    distance = np.linalg.norm(sun, axis=1)
    # Perihelion 0.983 AU in January, aphelion 1.017 AU in July.
    assert np.all((0.98 * 149597870.7 < distance) & (distance < 1.02 * 149597870.7))
    assert distance[0] < distance[6]

    # Declination must swing between the tropics and cross zero at the equinoxes.
    declination = np.rad2deg(np.arcsin(sun[:, 2] / distance))
    assert declination.min() < -23.0 and declination.max() > 23.0


def test_solar_elevation_matches_the_closed_form_culminations():
    """Checked against geometry rather than against a JPL ephemeris.

    Shipping a 17 MB binary ephemeris to test a series that is only good to
    0.01 degrees would be theatre. The culmination altitudes are exact
    geometry, which is a stronger check of the declination and the frame
    rotation than a numerical comparison at one arbitrary instant.

        upper culmination = 90 - |lat - dec|
        lower culmination = lat + dec - 90     (northern hemisphere)

    On the June solstice at 12.9716 N, dec = +23.44, so the Sun reaches
    79.5 degrees at local noon and -53.6 degrees at local midnight.
    """
    day = datetime(2026, 6, 21, tzinfo=timezone.utc)
    times = [day + timedelta(minutes=5 * i) for i in range(288)]
    elevations = np.rad2deg(solar_elevation(TEST_STATION, times))

    assert elevations.max() == pytest.approx(79.53, abs=1.0)
    assert elevations.min() == pytest.approx(-53.59, abs=1.0)
    assert -90.0 <= elevations.min() and elevations.max() <= 90.0

    # Culmination must happen at local solar noon: 12:00 minus the longitude
    # in hours, give or take the equation of time.
    noon_utc = times[int(np.argmax(elevations))]
    expected_hours = 12.0 - TEST_STATION.longitude_deg / 15.0
    actual_hours = noon_utc.hour + noon_utc.minute / 60.0
    assert actual_hours == pytest.approx(expected_hours, abs=0.3)


def test_solar_declination_reverses_between_solstices():
    """The obliquity term, checked by its most visible consequence."""
    def noon_elevation(day):
        times = [day + timedelta(minutes=5 * i) for i in range(288)]
        return float(np.max(np.rad2deg(solar_elevation(TEST_STATION, times))))

    june = noon_elevation(datetime(2026, 6, 21, tzinfo=timezone.utc))
    december = noon_elevation(datetime(2026, 12, 21, tzinfo=timezone.utc))
    # 12.97 N: noon altitude is 90 - |lat - dec|, so 79.5 in June against
    # 53.6 in December -- a swing of 25.9 degrees, which is 2 x 23.44 minus
    # the 2 x 12.97 the station's own latitude eats into it.
    assert june == pytest.approx(79.53, abs=1.0)
    assert december == pytest.approx(53.59, abs=1.0)
    assert june - december == pytest.approx(25.94, abs=1.0)


def test_shadow_model_has_an_umbra_a_penumbra_and_sunlight():
    """Walk a point across the shadow axis and hit all three states."""
    sun = np.array([[149597870.7, 0.0, 0.0]])
    # Directly behind the Earth at 7000 km: deep umbra.
    assert shadow_state(np.array([[-7000.0, 0.0, 0.0]]),
                        sun)[0] == Shadow.UMBRA.value
    # Same distance but well off the axis: full sunlight.
    assert shadow_state(np.array([[-7000.0, 9000.0, 0.0]]),
                        sun)[0] == Shadow.SUNLIT.value
    # On the sunward side, never in shadow.
    assert shadow_state(np.array([[7000.0, 0.0, 0.0]]),
                        sun)[0] == Shadow.SUNLIT.value

    # Sweeping outwards must pass through a penumbral band between them.
    offsets = np.linspace(6000.0, 7000.0, 400)
    states = shadow_state(
        np.stack([np.full_like(offsets, -7000.0), offsets,
                  np.zeros_like(offsets)], axis=1),
        np.repeat(sun, offsets.size, axis=0))
    assert Shadow.UMBRA.value in set(states)
    assert Shadow.PENUMBRA.value in set(states)
    assert Shadow.SUNLIT.value in set(states)


def test_conical_umbra_is_narrower_than_the_cylinder():
    """The distinction the conical model exists to capture.

    A cylindrical shadow would call anything within one Earth radius of the
    axis dark. The real umbra has already converged measurably by LEO.
    """
    sun = np.array([[149597870.7, 0.0, 0.0]])
    # Just inside a cylindrical shadow, at 6350 km off-axis and 7000 km behind.
    state = shadow_state(np.array([[-7000.0, 6350.0, 0.0]]), sun)[0]
    assert state != Shadow.UMBRA.value


def test_twilight_thresholds_are_ordered():
    assert (float(Twilight.SUNSET) > float(Twilight.CIVIL)
            > float(Twilight.NAUTICAL) > float(Twilight.ASTRONOMICAL))


def test_optical_visibility_needs_both_conditions(iss_2026):
    """Both halves of the conjunction, on a week that actually has some.

    Uses the 2026 element set rather than the 2008 one deliberately: visible
    passes come in seasons, when the orbit plane sits near the terminator, and
    the week following the 2008 fixture's epoch genuinely has none from a
    low-latitude site. Asserting that both outcomes occur is only meaningful
    over a window where both are possible.
    """
    station = Station.from_degrees("test site", 12.9716, 77.5946, 920.0,
                                   horizon=5.0)
    start = iss_2026.elements.epoch
    passes = find_passes(iss_2026, station, start, start + timedelta(days=5),
                         twilight=Twilight.CIVIL)
    assert passes

    for p in passes:
        assert p.illumination is not None
        visible = p.illumination.optically_visible
        assert np.all(visible <= p.illumination.satellite_sunlit)
        assert np.all(visible <= p.illumination.observer_dark)
        assert isinstance(p.illumination.summary(), str)

    # A predictor that says every pass is visible is not modelling anything;
    # so is one that says none ever are.
    assert {p.is_optically_visible for p in passes} == {True, False}


def test_the_2008_week_genuinely_has_no_visible_passes(iss):
    """The negative result, asserted rather than assumed.

    Every pass in that week is excluded for a stated physical reason -- the
    satellite is in shadow, or the station is in daylight -- and not because
    the illumination model silently failed.
    """
    station = Station.from_degrees("test site", 12.9716, 77.5946, 920.0,
                                   horizon=5.0)
    start = iss.elements.epoch
    passes = find_passes(iss, station, start, start + timedelta(days=7),
                         twilight=Twilight.CIVIL)
    assert len(passes) > 15
    assert not any(p.is_optically_visible for p in passes)

    reasons = {p.illumination.summary() for p in passes}
    assert any("shadow" in r for r in reasons)
    assert any("daylight" in r for r in reasons)


def test_a_stricter_twilight_never_adds_visible_passes(iss):
    start = iss.elements.epoch
    stop = start + timedelta(days=3)
    civil = find_passes(iss, TEST_STATION, start, stop, twilight=Twilight.CIVIL)
    astronomical = find_passes(iss, TEST_STATION, start, stop,
                               twilight=Twilight.ASTRONOMICAL)
    assert (sum(p.is_optically_visible for p in astronomical)
            <= sum(p.is_optically_visible for p in civil))


def test_skipping_illumination_leaves_the_field_empty(iss):
    start = iss.elements.epoch
    passes = find_passes(iss, TEST_STATION, start, start + timedelta(hours=12),
                         twilight=None)
    assert all(p.illumination is None for p in passes)
    assert all(p.is_optically_visible is False for p in passes)


# --- radio horizon ---------------------------------------------------------

def test_radio_horizon_from_a_balloon_is_hundreds_of_kilometres():
    """The number that surprises people, and the reason balloon mode exists."""
    ground = Station.from_degrees("chase car", 12.9716, 77.5946, 900.0)
    assert ground.radio_horizon_km(30.0) == pytest.approx(725.0, rel=0.02)
    # A handheld at sea level to a 30 km balloon is still ~618 km.
    sea_level = Station.from_degrees("beach", 0.0, 0.0, 0.0)
    assert sea_level.radio_horizon_km(30.0) == pytest.approx(618.0, rel=0.02)


# --- station configuration -------------------------------------------------

def test_station_config_round_trips(tmp_path):
    """The club's coordinates live in a file, not in the code."""
    from overpass.observe.station import load_stations

    (tmp_path / "roofline.txt").write_text("0 12\n90 4\n180 22\n270 5\n")
    (tmp_path / "stations.toml").write_text(
        '[[station]]\n'
        'name = "Club roof"\n'
        'latitude = 12.9716\n'
        'longitude = 77.5946\n'
        'altitude_m = 920\n'
        'horizon_file = "roofline.txt"\n'
        '\n'
        '[[station]]\n'
        'name = "Chase car"\n'
        'latitude = 13.5\n'
        'longitude = 77.0\n'
        'min_elevation = 1.0\n')

    stations = load_stations(tmp_path / "stations.toml")
    assert set(stations) == {"Club roof", "Chase car"}

    roof = stations["Club roof"]
    assert isinstance(roof.horizon, AzimuthMask)
    assert roof.horizon.worst_direction_deg() == pytest.approx((180.0, 22.0))
    assert roof.altitude_m == pytest.approx(920.0)

    car = stations["Chase car"]
    assert isinstance(car.horizon, FlatHorizon)
    assert math.degrees(car.horizon.min_elevation) == pytest.approx(1.0)


def test_a_surveyed_horizon_beats_a_guessed_threshold(tmp_path):
    """Given both, the survey wins -- it is strictly better information."""
    from overpass.observe.station import Station as S

    (tmp_path / "sky.txt").write_text("0 15\n180 15\n")
    station = S.from_config({"name": "x", "latitude": 0.0, "longitude": 0.0,
                             "min_elevation": 3.0,
                             "horizon_file": "sky.txt"}, base_dir=tmp_path)
    assert isinstance(station.horizon, AzimuthMask)


def test_station_config_rejects_duplicates_and_empties(tmp_path):
    from overpass.observe.station import load_stations

    (tmp_path / "empty.toml").write_text("# nothing here\n")
    with pytest.raises(ValueError, match="no \[\[station\]\]"):
        load_stations(tmp_path / "empty.toml")

    (tmp_path / "dupes.toml").write_text(
        '[[station]]\nname = "A"\nlatitude = 0\nlongitude = 0\n'
        '[[station]]\nname = "A"\nlatitude = 1\nlongitude = 1\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_stations(tmp_path / "dupes.toml")


def test_shipped_example_config_is_valid():
    """The example must actually load, or it is documentation that lies."""
    from pathlib import Path

    from overpass.observe.station import load_stations

    example = Path(__file__).resolve().parents[1] / "data" / "stations.example.toml"
    stations = load_stations(example)
    assert len(stations) == 2
    assert any("PLACEHOLDER" in name for name in stations)
