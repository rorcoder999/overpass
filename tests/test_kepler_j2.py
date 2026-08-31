"""Tests for the educational propagators.

These modules are not on the answer path, but they are only worth having if
they are correct, so they get the same treatment: Kepler's equation must
round-trip at high eccentricity, the J2 rates must reproduce the three
textbook results (nodal regression, sun-synchronous inclination, critical
inclination), and both must agree with reference SGP4 near epoch and diverge
from it in the expected direction afterwards.
"""

import math
from datetime import timedelta

import numpy as np
import pytest

from overpass.ingest.tle import parse_tle_file
from overpass.propagate.j2 import (
    CRITICAL_INCLINATION,
    J2SecularPropagator,
    secular_rates,
    sun_synchronous_inclination,
)
from overpass.propagate.kepler import (
    MU_WGS72,
    KeplerConvergenceError,
    TwoBodyPropagator,
    semi_major_axis,
    solve_kepler,
    true_anomaly_from_eccentric,
)
from overpass.propagate.sgp4_wrapper import SGP4Propagator


@pytest.fixture
def iss_elements(fixtures):
    return parse_tle_file((fixtures / "iss.tle").read_text())[0]


# --- Kepler's equation ----------------------------------------------------

@pytest.mark.parametrize("e", [0.0, 0.001, 0.1, 0.5, 0.8, 0.9, 0.95, 0.99])
def test_kepler_round_trips_at_every_eccentricity(e):
    """M -> E -> M must close. e = 0.9 is where naive Newton starts to fail."""
    m = np.linspace(-math.pi, math.pi, 721)
    e_anom = solve_kepler(m, e)
    residual = e_anom - e * np.sin(e_anom) - m
    assert np.max(np.abs(residual)) < 1e-12, f"e={e}"


def test_kepler_handles_the_hard_case_near_perigee():
    """Near perigee at high e the derivative 1 - e cos E nearly vanishes."""
    e = 0.99
    m = np.array([1e-9, 1e-6, 1e-3, -1e-3, -1e-6])
    e_anom = solve_kepler(m, e)
    assert np.max(np.abs(e_anom - e * np.sin(e_anom) - m)) < 1e-12


def test_kepler_preserves_revolution_count():
    """M grows without bound as a satellite orbits, and E must follow it.

    Returning E wrapped into (-pi, pi] would be defensible but would make the
    true anomaly jump at every perigee passage, so E carries the revolutions.
    """
    a = solve_kepler(np.array([0.7]), 0.6)
    b = solve_kepler(np.array([0.7 + 2 * math.pi]), 0.6)
    assert float(b[0] - a[0]) == pytest.approx(2 * math.pi, abs=1e-12)
    c = solve_kepler(np.array([0.7 - 40 * math.pi]), 0.6)
    assert float(c[0] - a[0]) == pytest.approx(-40 * math.pi, abs=1e-11)


def test_circular_orbit_has_e_equal_to_m():
    m = np.linspace(-math.pi, math.pi, 11)
    assert np.allclose(solve_kepler(m, 0.0), m, atol=1e-14)


@pytest.mark.parametrize("e", [-0.1, 1.0, 1.5])
def test_non_elliptical_eccentricity_is_refused(e):
    with pytest.raises(ValueError, match="elliptical"):
        solve_kepler(np.array([0.5]), e)


def test_true_anomaly_leads_eccentric_anomaly_before_apogee():
    """Basic geometry check: nu > E on the way out from perigee."""
    e = 0.5
    e_anom = np.array([0.5])
    nu = true_anomaly_from_eccentric(e_anom, e)
    assert float(nu[0]) > float(e_anom[0])
    # ...and they coincide at perigee and apogee.
    assert float(true_anomaly_from_eccentric(np.array([0.0]), e)[0]) == \
        pytest.approx(0.0, abs=1e-14)
    assert float(true_anomaly_from_eccentric(np.array([math.pi]), e)[0]) == \
        pytest.approx(math.pi, abs=1e-14)


def test_semi_major_axis_from_mean_motion(iss_elements):
    """A 92-minute orbit is a ~6730 km semi-major axis: ~350 km altitude."""
    a = semi_major_axis(iss_elements.mean_motion)
    assert 6700 < a < 6760
    # Kepler's third law, run backwards.
    n = math.sqrt(MU_WGS72 / a ** 3) * 60.0
    assert n == pytest.approx(iss_elements.mean_motion, rel=1e-12)


# --- two-body propagation -------------------------------------------------

def test_two_body_conserves_energy_and_angular_momentum(iss_elements):
    prop = TwoBodyPropagator(iss_elements)
    epoch = iss_elements.epoch
    state = prop.at_many([epoch + timedelta(minutes=m) for m in range(0, 200, 7)])

    r = np.linalg.norm(state.position_km, axis=1)
    v = np.linalg.norm(state.velocity_km_s, axis=1)
    energy = 0.5 * v ** 2 - MU_WGS72 / r
    h = np.cross(state.position_km, state.velocity_km_s)

    assert np.ptp(energy) / abs(energy.mean()) < 1e-12
    assert np.ptp(np.linalg.norm(h, axis=1)) / np.linalg.norm(h[0]) < 1e-12
    # The orbit plane must not move at all without perturbations.
    normals = h / np.linalg.norm(h, axis=1)[:, None]
    assert np.max(np.abs(normals - normals[0])) < 1e-12


def test_two_body_agrees_with_sgp4_at_epoch(iss_elements):
    """Not exactly -- SGP4 mean elements are not osculating elements.

    The offset at t=0 is the short-period correction SGP4 applies and we do
    not, which for ISS is tens of kilometres. Being explicit about that is the
    point of the exercise; a two-body propagator that appeared to agree
    perfectly would mean the mean/osculating distinction had been fudged.
    """
    epoch = iss_elements.epoch
    reference = SGP4Propagator(iss_elements, warn_on_stale=False).at(epoch)
    ours = TwoBodyPropagator(iss_elements).at(epoch)
    offset = np.linalg.norm(reference.position_km[0] - ours.position_km[0])
    assert 1.0 < offset < 60.0


def test_two_body_output_is_tagged_teme(iss_elements):
    from overpass.propagate.frames import Frame
    assert TwoBodyPropagator(iss_elements).at(
        iss_elements.epoch).frame is Frame.TEME


# --- J2 -------------------------------------------------------------------

def test_iss_node_regresses_about_five_degrees_per_day(iss_elements):
    a = semi_major_axis(iss_elements.mean_motion)
    rates = secular_rates(a, iss_elements.eccentricity, iss_elements.inclination)
    assert -5.2 < rates.raan_deg_per_day < -4.8
    # Perigee advances for a 51.6-degree orbit (below the critical inclination).
    assert rates.arg_perigee_deg_per_day > 0.0


def test_sun_synchronous_inclination_is_about_98_degrees():
    """A 700 km sun-synchronous orbit is retrograde at ~98.2 degrees."""
    a = 6378.135 + 700.0
    i = math.degrees(sun_synchronous_inclination(a))
    assert 98.0 < i < 98.5

    # And it does what it says: the node keeps pace with the Sun.
    rates = secular_rates(a, 0.0, math.radians(i))
    assert rates.raan_deg_per_day == pytest.approx(360.0 / 365.2421897, rel=1e-6)


def test_no_sun_synchronous_orbit_exists_far_from_earth():
    with pytest.raises(ValueError, match="no sun-synchronous"):
        sun_synchronous_inclination(42164.0)


def test_perigee_stops_rotating_at_the_critical_inclination():
    """5 cos^2 i - 1 = 0 at 63.4 degrees. Molniya orbits live there."""
    assert math.degrees(CRITICAL_INCLINATION) == pytest.approx(63.4349, abs=1e-3)
    a = 26562.0                      # Molniya semi-major axis
    rates = secular_rates(a, 0.72, CRITICAL_INCLINATION)
    assert abs(rates.arg_perigee_deg_per_day) < 1e-12


def test_j2_rates_scale_the_way_the_formula_says():
    """Rates fall off as a^-3.5, so a GEO node barely moves."""
    leo = secular_rates(6778.0, 0.0, math.radians(51.6))
    geo = secular_rates(42164.0, 0.0, math.radians(51.6))
    ratio = leo.raan_dot / geo.raan_dot
    assert ratio == pytest.approx((42164.0 / 6778.0) ** 3.5, rel=1e-9)


def test_j2_propagator_moves_the_orbit_plane(iss_elements):
    """The difference from two-body, in one assertion."""
    epoch = iss_elements.epoch
    times = [epoch, epoch + timedelta(days=1)]

    two_body = TwoBodyPropagator(iss_elements).at_many(times)
    with_j2 = J2SecularPropagator(iss_elements).at_many(times)

    def node_of(state, i):
        h = np.cross(state.position_km[i], state.velocity_km_s[i])
        return math.atan2(h[0], -h[1])

    assert abs(node_of(two_body, 1) - node_of(two_body, 0)) < 1e-9
    drift = math.degrees(node_of(with_j2, 1) - node_of(with_j2, 0))
    drift = (drift + 180.0) % 360.0 - 180.0
    assert -5.2 < drift < -4.8


def test_j2_beats_two_body_against_reference_sgp4(iss_elements):
    """The whole justification for the module: adding J2 must help, a lot."""
    epoch = iss_elements.epoch
    times = [epoch + timedelta(hours=h) for h in range(0, 25, 3)]

    reference = SGP4Propagator(iss_elements, warn_on_stale=False).at_many(times)
    two_body = TwoBodyPropagator(iss_elements).at_many(times)
    with_j2 = J2SecularPropagator(iss_elements).at_many(times)

    err_2b = np.linalg.norm(reference.position_km - two_body.position_km, axis=1)
    err_j2 = np.linalg.norm(reference.position_km - with_j2.position_km, axis=1)

    assert err_j2[-1] < err_2b[-1]
    # Two-body is hundreds of km out after a day; J2 is several times better
    # but still nowhere near good enough to use, which is the lesson.
    assert err_2b[-1] > 100.0
    assert err_j2[-1] > 10.0
    assert err_j2[-1] < 0.5 * err_2b[-1]
