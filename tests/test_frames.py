"""Frame and time-scale tests.

Two independent checks run here. The first is against skyfield, a completely
separate implementation of the same TEME->ITRF conversion; skyfield is a
TEST-ONLY dependency precisely so that this comparison means something rather
than comparing our code to itself. The second is self-consistency: geodetic
round trips, rotation-matrix properties, and the type guard that stops a TEME
vector reaching a geodetic routine.

The type guard tests are not ceremony. Treating SGP4 output as though it were
already Earth-fixed, or as though it were J2000, is the classic failure in this
domain, and it produces output that looks entirely plausible.
"""

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from overpass.ingest.tle import parse_tle_file
from overpass.propagate.frames import (
    DEFAULT_EOP,
    EOP,
    WGS84_A_KM,
    WGS84_B_KM,
    Frame,
    FrameError,
    ITRFState,
    PEFState,
    TEMEState,
    ecef_to_geodetic,
    geodetic_to_ecef,
    gmst,
    itrf_to_geodetic,
    julian_date,
    pef_to_itrf,
    rot1,
    rot2,
    rot3,
    subpoint,
    teme_to_itrf,
    teme_to_pef,
)
from overpass.propagate.sgp4_wrapper import SGP4Propagator


@pytest.fixture
def iss_propagator(fixtures):
    elements = parse_tle_file((fixtures / "iss.tle").read_text())[0]
    return SGP4Propagator(elements, warn_on_stale=False)


@pytest.fixture
def sample_times(iss_propagator):
    epoch = iss_propagator.elements.epoch
    return [epoch + timedelta(minutes=m) for m in (0, 7, 23, 91, 400, 1440)]


# --- time -----------------------------------------------------------------

@pytest.mark.parametrize("when,expected_jd", [
    (datetime(2000, 1, 1, 12, tzinfo=timezone.utc), 2451545.0),
    (datetime(1957, 10, 4, 19, 28, 34, tzinfo=timezone.utc), 2436116.31150),
    (datetime(2024, 3, 1, 0, tzinfo=timezone.utc), 2460370.5),
])
def test_julian_date_against_known_values(when, expected_jd):
    jd, fr = julian_date(when)
    assert jd + fr == pytest.approx(expected_jd, abs=1e-5)


def test_julian_date_refuses_naive_datetimes():
    with pytest.raises(ValueError, match="timezone-aware"):
        julian_date(datetime(2024, 1, 1))


def test_julian_date_splits_without_losing_the_fraction():
    """The split is the point: a bare JD loses microseconds by 2024."""
    when = datetime(2024, 3, 1, 12, 34, 56, 789012, tzinfo=timezone.utc)
    jd, fr = julian_date(when)
    assert jd % 1.0 == 0.5           # whole days, offset by the noon epoch
    seconds = fr * 86400.0
    assert seconds == pytest.approx(12 * 3600 + 34 * 60 + 56.789012, abs=1e-6)


def test_gmst_matches_skyfield():
    """GMST is the single angle the whole ground track hangs on."""
    from skyfield.sgp4lib import theta_GMST1982

    for when in (datetime(2000, 1, 1, 12, tzinfo=timezone.utc),
                 datetime(2008, 9, 20, 12, 25, 40, tzinfo=timezone.utc),
                 datetime(2024, 6, 30, 3, 17, 5, tzinfo=timezone.utc),
                 datetime(2031, 12, 25, 23, 59, 59, tzinfo=timezone.utc)):
        jd, fr = julian_date(when)
        theirs, _ = theta_GMST1982(jd, fr)
        ours = float(gmst(jd, fr))
        delta = (ours - float(theirs) + math.pi) % (2 * math.pi) - math.pi
        # 5e-11 rad is ten micro-arcseconds -- double-precision noise in a
        # cubic evaluated at a Julian date of 2.45 million. Observed worst
        # case across these four epochs is 1.0e-11.
        assert abs(delta) < 5e-11, f"{when}: GMST differs by {delta:.3e} rad"


def test_gmst_advances_by_one_sidereal_day():
    a = float(gmst(*julian_date(datetime(2024, 1, 1, tzinfo=timezone.utc))))
    b = float(gmst(*julian_date(
        datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(
            hours=23, minutes=56, seconds=4.0905))))
    delta = (b - a + math.pi) % (2 * math.pi) - math.pi
    assert abs(delta) < 1e-5


def test_dut1_moves_gmst_by_the_expected_amount():
    """0.9 s of UT1 error is 13.5 arcseconds of rotation, and no more."""
    when = datetime(2024, 6, 1, tzinfo=timezone.utc)
    jd, fr = julian_date(when)
    without = float(gmst(jd, fr))
    with_dut1 = float(gmst(jd, fr + 0.9 / 86400.0))
    arcsec = math.degrees(abs(with_dut1 - without)) * 3600.0
    assert arcsec == pytest.approx(13.54, rel=0.02)


# --- rotations ------------------------------------------------------------

@pytest.mark.parametrize("rot", [rot1, rot2, rot3])
def test_rotations_are_orthonormal(rot):
    m = rot(0.7)
    assert np.allclose(m @ m.T, np.eye(3), atol=1e-15)
    assert np.linalg.det(m) == pytest.approx(1.0)


def test_rot3_rotates_the_frame_not_the_vector():
    """A vector on +X, viewed from a frame turned 90 degrees, lies on -Y."""
    got = rot3(math.pi / 2) @ np.array([1.0, 0.0, 0.0])
    assert np.allclose(got, [0.0, -1.0, 0.0], atol=1e-15)


# --- the type guard -------------------------------------------------------

def test_geodetic_conversion_refuses_a_teme_vector(iss_propagator):
    """The classic bug, made unrepresentable."""
    state = iss_propagator.at(iss_propagator.elements.epoch)
    assert isinstance(state, TEMEState)
    with pytest.raises(FrameError) as excinfo:
        itrf_to_geodetic(state)
    assert "TEME" in str(excinfo.value)


def test_conversions_refuse_the_wrong_end_of_the_chain(iss_propagator):
    state = iss_propagator.at(iss_propagator.elements.epoch)
    pef = teme_to_pef(state)
    itrf = pef_to_itrf(pef)
    with pytest.raises(FrameError):
        teme_to_pef(pef)          # already rotated once
    with pytest.raises(FrameError):
        pef_to_itrf(state)        # skipped the GMST rotation
    with pytest.raises(FrameError):
        teme_to_pef(itrf)


def test_states_carry_their_frame_and_cannot_be_relabelled(iss_propagator):
    state = iss_propagator.at(iss_propagator.elements.epoch)
    assert state.frame is Frame.TEME
    assert teme_to_pef(state).frame is Frame.PEF
    assert teme_to_itrf(state).frame is Frame.ITRF
    # FRAME is a class attribute, so it is not a constructor argument at all.
    with pytest.raises(TypeError):
        TEMEState(frame=Frame.ITRF, times=(), position_km=np.zeros((0, 3)),
                  velocity_km_s=np.zeros((0, 3)), epoch_age_days=np.zeros(0))


# --- TEME -> ITRF, against skyfield --------------------------------------

def test_teme_to_itrf_matches_skyfield(iss_propagator, sample_times):
    """Independent implementation, same answer, or the frames are wrong."""
    from skyfield.sgp4lib import TEME_to_ITRF

    state = iss_propagator.at_many(sample_times)
    ours = teme_to_itrf(state)

    for i, when in enumerate(sample_times):
        jd, fr = julian_date(when)
        # Skyfield's rotating-frame term is expressed per day, so hand it
        # km/day and convert back. Both sides are given the same UTC-as-UT1
        # time, which isolates the frame maths from the DUT1 approximation
        # (quantified separately below).
        r_theirs, v_theirs = TEME_to_ITRF(
            jd, state.position_km[i], state.velocity_km_s[i] * 86400.0,
            fraction_ut1=fr)
        v_theirs = np.asarray(v_theirs) / 86400.0

        # Micrometres and micrometres per second: pure floating-point noise.
        assert np.allclose(ours.position_km[i], r_theirs, atol=1e-6), when
        assert np.allclose(ours.velocity_km_s[i], v_theirs, atol=1e-9), when


def _skyfield_satellite(fixtures):
    from sgp4.api import Satrec
    from skyfield.api import EarthSatellite, load

    ts = load.timescale()
    line1, line2 = (fixtures / "iss.tle").read_text().splitlines()[1:3]
    return EarthSatellite.from_satrec(Satrec.twoline2rv(line1, line2), ts), ts


def test_subpoint_matches_skyfield_to_the_dut1_budget(iss_propagator, sample_times,
                                                      fixtures):
    """Full chain end to end, with UTC standing in for UT1 as we ship it.

    Skyfield applies the real DUT1 from IERS tables; we default it to zero.
    The residual is therefore the cost of that approximation and nothing else,
    and it must stay inside the budget the module docstring claims: DUT1 is
    bounded by 0.9 s, which is 13.5 arcseconds, which is 0.00375 degrees.
    """
    satellite, ts = _skyfield_satellite(fixtures)
    ours = subpoint(iss_propagator.at_many(sample_times))

    for i, when in enumerate(sample_times):
        theirs = satellite.at(ts.from_datetime(when)).subpoint()
        assert float(ours.latitude_deg[i]) == pytest.approx(
            theirs.latitude.degrees, abs=1e-5), when
        assert float(ours.longitude_deg[i]) == pytest.approx(
            theirs.longitude.degrees, abs=0.00375), when
        assert float(ours.altitude_km[i]) == pytest.approx(
            theirs.elevation.km, abs=2e-3), when


def test_subpoint_matches_skyfield_exactly_given_the_same_ut1(iss_propagator,
                                                              sample_times,
                                                              fixtures):
    """Feed the real DUT1 through the EOP hook and the residual disappears.

    Together with the test above this pins down exactly where the two
    implementations differ: the time scale, not the geometry. If the frame
    maths were wrong, supplying DUT1 would not fix it.
    """
    satellite, ts = _skyfield_satellite(fixtures)

    for when in sample_times:
        t = ts.from_datetime(when)
        state = iss_propagator.at(when)
        ours = subpoint(state, EOP(dut1=t.dut1))
        theirs = satellite.at(t).subpoint()
        # 1e-6 degrees is 11 cm on the ground. What is left is skyfield's
        # iterative geodetic solver against our closed-form one, not a frame
        # disagreement: our own round trip closes to a millimetre.
        assert float(ours.latitude_deg[0]) == pytest.approx(
            theirs.latitude.degrees, abs=1e-6), when
        assert float(ours.longitude_deg[0]) == pytest.approx(
            theirs.longitude.degrees, abs=1e-6), when


def test_ignoring_the_gmst_rotation_is_visibly_wrong(iss_propagator):
    """Quantify the bug this module exists to prevent.

    Reading TEME as though it were already Earth-fixed leaves the sub-point
    off by the whole GMST angle -- typically most of a hemisphere.
    """
    state = iss_propagator.at(iss_propagator.elements.epoch)
    correct = subpoint(state)
    naive = ecef_to_geodetic(state.position_km)     # skipping the rotation
    error_deg = abs(float(correct.longitude_deg[0] - naive.longitude_deg[0]))
    error_deg = min(error_deg, 360.0 - error_deg)
    assert error_deg > 30.0


# --- polar motion ---------------------------------------------------------

def test_polar_motion_is_the_identity_with_default_eop(iss_propagator):
    state = iss_propagator.at(iss_propagator.elements.epoch)
    pef = teme_to_pef(state)
    itrf = pef_to_itrf(pef, DEFAULT_EOP)
    assert np.array_equal(pef.position_km, itrf.position_km)


def test_polar_motion_hook_moves_the_position_by_metres(iss_propagator):
    """Real xp/yp are a few tenths of an arcsecond: tens of metres at LEO."""
    state = iss_propagator.at(iss_propagator.elements.epoch)
    pef = teme_to_pef(state)
    arcsec = math.radians(0.3 / 3600.0)
    moved = pef_to_itrf(pef, EOP(xp=arcsec, yp=arcsec))
    shift_m = np.linalg.norm(moved.position_km - pef.position_km) * 1000.0
    assert 1.0 < shift_m < 100.0


def test_velocity_picks_up_the_rotating_frame_term(iss_propagator):
    """Forgetting -omega x r is a Doppler curve with the wrong amplitude."""
    state = iss_propagator.at(iss_propagator.elements.epoch)
    pef = teme_to_pef(state)
    speed_inertial = np.linalg.norm(state.velocity_km_s[0])
    speed_fixed = np.linalg.norm(pef.velocity_km_s[0])
    # At ISS altitude the co-rotation term is a few hundred m/s.
    assert 0.1 < abs(speed_inertial - speed_fixed) < 0.6


# --- geodetic -------------------------------------------------------------

@pytest.mark.parametrize("lat_deg,lon_deg,alt_km", [
    (0.0, 0.0, 0.0),
    (12.9716, 77.5946, 0.920),        # Bangalore, a plausible club site
    (-33.8688, 151.2093, 0.058),
    (89.9, -179.9, 0.0),
    (-89.9, 179.9, 12.0),
    (45.0, 90.0, 400.0),
    (51.6, -0.1, 35786.0),            # geostationary altitude
])
def test_geodetic_round_trip_to_the_millimetre(lat_deg, lon_deg, alt_km):
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    ecef = geodetic_to_ecef(lat, lon, alt_km)
    back = ecef_to_geodetic(ecef)
    assert float(back.latitude_deg[0]) == pytest.approx(lat_deg, abs=1e-9)
    assert float(back.longitude_deg[0]) == pytest.approx(lon_deg, abs=1e-9)
    assert float(back.altitude_km[0]) == pytest.approx(alt_km, abs=1e-6)


def test_ellipsoid_poles_and_equator():
    """Sanity: the ellipsoid really is flattened by 21 km."""
    equator = geodetic_to_ecef(0.0, 0.0, 0.0)[0]
    pole = geodetic_to_ecef(math.pi / 2, 0.0, 0.0)[0]
    assert np.linalg.norm(equator) == pytest.approx(WGS84_A_KM, abs=1e-9)
    assert np.linalg.norm(pole) == pytest.approx(WGS84_B_KM, abs=1e-9)
    assert WGS84_A_KM - WGS84_B_KM == pytest.approx(21.385, abs=1e-3)


def test_spherical_earth_shortcut_is_wrong_by_tens_of_kilometres():
    """Why Olson rather than ``alt = |r| - R``.

    The naive version is not a rounding difference; at mid-latitude it puts the
    satellite in the wrong place by more than the width of a pass.
    """
    lat_deg, alt_km = 45.0, 400.0
    ecef = geodetic_to_ecef(math.radians(lat_deg), 0.0, alt_km)
    naive_alt = float(np.linalg.norm(ecef[0]) - WGS84_A_KM)
    assert abs(naive_alt - alt_km) > 10.0

    # And the geocentric latitude differs from the geodetic one by ~0.19 deg.
    geocentric = math.degrees(math.asin(ecef[0][2] / np.linalg.norm(ecef[0])))
    assert abs(geocentric - lat_deg) > 0.15


def test_geodetic_conversion_is_vectorised(iss_propagator):
    epoch = iss_propagator.elements.epoch
    state = iss_propagator.over(epoch, epoch + timedelta(hours=2),
                                timedelta(seconds=30))
    ground = subpoint(state)
    assert len(ground) == len(state) == 241
    assert np.all(np.abs(ground.latitude_deg) <= 90.0)
    assert np.all(np.abs(ground.longitude_deg) <= 180.0)
    # ISS never leaves its inclination band.
    assert np.max(np.abs(ground.latitude_deg)) < 52.0
    assert np.all(ground.altitude_km > 300.0)


def test_position_inside_the_earth_is_refused():
    with pytest.raises(ValueError, match="inside the Earth"):
        ecef_to_geodetic(np.array([[1.0, 0.0, 0.0]]))
