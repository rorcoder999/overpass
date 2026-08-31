"""Balloon mode tests.

The tests that matter most here are the reuse ones. If a balloon trajectory
can be handed to the satellite pass finder, the satellite link sweep and the
satellite Doppler curve and they all just work, then the claim that this is a
shared engine rather than a parallel implementation is true. If any of them
needed a special case, it would not be.

The rest check physics that has a right answer: the ISA against its published
values, burst altitude against the observed 4x envelope growth, descent rate
against the 1/sqrt(rho) law, and the horizon coefficient against sqrt(2R).
"""

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from overpass.balloon.atmosphere import (
    RHO0,
    AboveModelCeiling,
    balloon_diameter_m,
    burst_altitude_m,
    conditions,
    density_kg_m3,
    density_ratio,
    parachute_area_for_landing_speed,
    pressure_pa,
    temperature_k,
    terminal_velocity_m_s,
)
from overpass.balloon.chase import best_chase_position, chase_profile
from overpass.balloon.flight import (
    FlightProfile,
    WindLayer,
    WindProfile,
    predict,
    summarise,
)
from overpass.balloon.horizon import (
    GEOMETRIC_COEFFICIENT,
    REFRACTED_COEFFICIENT,
    altitude_for_range_km,
    compare_with_exact,
    horizon_distance_km,
    radio_horizon_km,
)
from overpass.balloon.trajectory import (
    BalloonTrajectory,
    Fix,
    OutsideFlight,
    describe_telemetry_age,
)
from overpass.link import PRESETS, doppler_curve, sweep_look_angles
from overpass.observe import Station, look_angles
from overpass.propagate.frames import Frame, ITRFState
from overpass.propagate.source import PositionSource

LAUNCH = datetime(2026, 9, 5, 3, 30, tzinfo=timezone.utc)
LAUNCH_SITE = (12.9716, 77.5946, 920.0)


@pytest.fixture
def wind():
    """A plausible mid-latitude profile, including the stratospheric reversal."""
    return WindProfile((
        WindLayer.from_meteorological(0, 4.0, 250.0),
        WindLayer.from_meteorological(3000, 12.0, 260.0),
        WindLayer.from_meteorological(10000, 28.0, 270.0),
        WindLayer.from_meteorological(20000, 6.0, 90.0),
        WindLayer.from_meteorological(30000, 14.0, 95.0),
    ))


@pytest.fixture
def flight(wind):
    return predict(FlightProfile(), LAUNCH, LAUNCH_SITE[0], LAUNCH_SITE[1],
                   launch_altitude_m=LAUNCH_SITE[2], wind=wind, name="Nebula-1")


@pytest.fixture
def chase_car():
    return Station.from_degrees("chase car", 12.90, 77.75, 900.0, horizon=1.0)


# --- the ISA --------------------------------------------------------------

@pytest.mark.parametrize("altitude_m,temp_c,pressure_hpa", [
    (0.0, 15.0, 1013.25),
    (5000.0, -17.5, 540.2),
    (11000.0, -56.5, 226.3),      # tropopause
    (20000.0, -56.5, 54.7),       # top of the isothermal layer
    (30000.0, -46.5, 11.7),
])
def test_isa_matches_its_published_values(altitude_m, temp_c, pressure_hpa):
    at = conditions(altitude_m)
    assert at.temperature_c == pytest.approx(temp_c, abs=0.1)
    assert at.pressure_pa / 100.0 == pytest.approx(pressure_hpa, rel=0.002)


def test_the_tropopause_really_is_isothermal():
    assert (float(temperature_k(11000.0))
            == pytest.approx(float(temperature_k(20000.0)), abs=1e-9))
    # ...and the stratosphere above it warms again.
    assert float(temperature_k(30000.0)) > float(temperature_k(20000.0))


def test_density_falls_by_two_orders_of_magnitude_by_thirty_km():
    assert float(density_ratio(30000.0)) == pytest.approx(0.0147, rel=0.02)
    assert float(density_kg_m3(0.0)) == pytest.approx(RHO0, rel=1e-3)


def test_isa_refuses_to_extrapolate_past_its_ceiling():
    with pytest.raises(AboveModelCeiling, match="32000"):
        temperature_k(40000.0)


# --- balloon physics ------------------------------------------------------

def test_envelope_grows_fourfold_by_thirty_km():
    """Density ratio to the -1/3: (1/0.0147)^(1/3) is about 4.1."""
    assert float(balloon_diameter_m(2.0, 30000.0)) == pytest.approx(8.16,
                                                                    rel=0.02)
    assert float(balloon_diameter_m(2.0, 0.0)) == pytest.approx(2.0)


def test_burst_altitude_matches_the_real_world_figure():
    """A 2 m launch diameter and an 8 m burst diameter bursts near 30 km."""
    assert burst_altitude_m(2.0, 8.0) / 1000.0 == pytest.approx(29.6, abs=0.5)
    # Bigger launch diameter (more free lift, less headroom) bursts lower.
    assert burst_altitude_m(2.5, 8.0) < burst_altitude_m(2.0, 8.0)


def test_a_balloon_that_cannot_reach_its_burst_diameter_is_a_floater():
    with pytest.raises(ValueError, match="float"):
        burst_altitude_m(0.5, 20.0)


def test_burst_diameter_must_exceed_launch_diameter():
    with pytest.raises(ValueError, match="burst diameter"):
        burst_altitude_m(3.0, 2.0)


def test_descent_rate_follows_one_over_root_rho():
    """The reason descent is fast at the top and gentle at the bottom."""
    area = parachute_area_for_landing_speed(2.0, 5.0)
    at_sea_level = float(terminal_velocity_m_s(2.0, area, 0.0))
    at_30km = float(terminal_velocity_m_s(2.0, area, 30000.0))

    assert at_sea_level == pytest.approx(5.0, abs=0.05)
    assert at_30km / at_sea_level == pytest.approx(
        math.sqrt(1.0 / float(density_ratio(30000.0))), rel=0.01)
    assert 35.0 < at_30km < 45.0


def test_parachute_sizing_round_trips():
    area = parachute_area_for_landing_speed(3.5, 6.0)
    assert float(terminal_velocity_m_s(3.5, area, 0.0)) == pytest.approx(6.0,
                                                                         abs=0.05)


# --- wind -----------------------------------------------------------------

def test_meteorological_bearing_is_flipped_to_a_drift_direction():
    """A wind *from* the west blows you *to* the east. Getting this wrong puts
    the payload the right distance on the wrong side of the launch site."""
    layer = WindLayer.from_meteorological(0.0, 10.0, 270.0)
    assert math.degrees(layer.bearing_to_rad) == pytest.approx(90.0)
    east, north = WindProfile((layer,)).velocity_ms(0.0)
    assert east == pytest.approx(10.0, abs=1e-9)
    assert north == pytest.approx(0.0, abs=1e-9)


def test_wind_interpolates_components_not_bearings():
    """Interpolating across the 0/360 wrap would give a wind blowing south."""
    profile = WindProfile((
        WindLayer(0.0, 10.0, math.radians(350.0)),
        WindLayer(1000.0, 10.0, math.radians(10.0)),
    ))
    east, north = profile.velocity_ms(500.0)
    # Compare on the circle: a bearing of 360 and a bearing of 0 are the same
    # direction, and the failure this guards against is 180 degrees away.
    bearing = math.degrees(math.atan2(east, north))
    assert abs((bearing + 180.0) % 360.0 - 180.0) < 1.0   # due north
    assert north > 9.0


def test_calm_air_gives_no_drift():
    assert WindProfile.calm().velocity_ms(10000.0) == (0.0, 0.0)


# --- the flight -----------------------------------------------------------

def test_flight_ascends_bursts_and_descends(flight):
    summary = summarise(flight)
    assert summary.burst_altitude_m / 1000.0 == pytest.approx(30.0, abs=1.5)
    assert summary.launch_time < summary.burst_time < summary.landing_time

    # Ascent at a constant 5 m/s from 0.92 km to 30 km is about 97 minutes.
    assert 90 < summary.ascent_duration.total_seconds() / 60 < 105
    # Descent is much faster because it starts in thin air.
    assert summary.descent_duration < summary.ascent_duration
    assert 0.3 < (summary.descent_duration / summary.ascent_duration) < 0.6


def test_ascent_rate_is_constant_and_descent_rate_is_not(flight):
    burst = flight.burst_time
    ascending = [flight.vertical_rate_m_s(LAUNCH + timedelta(minutes=m))
                 for m in (10, 40, 80)]
    assert all(r == pytest.approx(5.0, abs=0.2) for r in ascending)

    just_after = flight.vertical_rate_m_s(burst + timedelta(seconds=30))
    near_ground = flight.vertical_rate_m_s(flight.stop - timedelta(seconds=30))
    assert just_after < -20.0
    assert -10.0 < near_ground < -3.0


def test_the_flight_drifts_downwind(flight):
    """Westerlies below 20 km dominate, so the payload lands east of launch."""
    summary = summarise(flight)
    assert summary.landing_longitude_deg > LAUNCH_SITE[1]
    assert 30.0 < summary.range_km < 150.0
    assert 45.0 < summary.bearing_deg < 135.0        # broadly eastward


def test_calm_air_lands_where_it_launched():
    still = predict(FlightProfile(), LAUNCH, *LAUNCH_SITE[:2],
                    launch_altitude_m=LAUNCH_SITE[2], wind=WindProfile.calm())
    assert summarise(still).range_km < 0.1


def test_launch_must_be_below_burst():
    with pytest.raises(ValueError, match="burst altitude"):
        predict(FlightProfile(burst_diameter_m=1.75), LAUNCH, *LAUNCH_SITE[:2],
                launch_altitude_m=40000.0)


def test_naive_launch_time_is_refused():
    with pytest.raises(ValueError, match="timezone-aware"):
        predict(FlightProfile(), datetime(2026, 9, 5, 3, 30), *LAUNCH_SITE[:2])


# --- the trajectory as a position source ----------------------------------

def test_a_balloon_trajectory_is_a_position_source(flight, fixtures):
    """The claim the whole module rests on: both kinds satisfy one protocol."""
    from overpass.ingest.tle import parse_tle_file
    from overpass.propagate.sgp4_wrapper import SGP4Propagator

    satellite = SGP4Propagator(
        parse_tle_file((fixtures / "iss_2026.tle").read_text())[0],
        warn_on_stale=False)

    assert isinstance(flight, PositionSource)
    assert isinstance(satellite, PositionSource)

    # And the surface really is the same one, not two protocols that happen to
    # share a name: every member resolves on both.
    for member in ("name", "norad_id", "at", "at_many", "epoch_age"):
        assert hasattr(flight, member), member
        assert hasattr(satellite, member), member


def test_trajectory_returns_a_tagged_itrf_state(flight):
    """Earth-fixed natively -- a balloon is carried along by the atmosphere."""
    state = flight.at(LAUNCH + timedelta(minutes=30))
    assert isinstance(state, ITRFState)
    assert state.frame is Frame.ITRF


def test_trajectory_refuses_to_extrapolate(flight):
    with pytest.raises(OutsideFlight, match="next district"):
        flight.at(LAUNCH - timedelta(minutes=1))
    with pytest.raises(OutsideFlight):
        flight.at(flight.stop + timedelta(minutes=1))


def test_trajectory_interpolation_does_not_ring_at_burst(flight):
    """A cubic spline would overshoot the burst kink and invent altitude."""
    burst = flight.burst_time
    apogee = flight.apogee[1]
    around = [burst + timedelta(seconds=s) for s in range(-60, 61, 5)]
    altitudes = [flight.altitude_m(t) for t in around]
    assert max(altitudes) <= apogee + 1.0


def test_trajectory_needs_at_least_two_fixes():
    with pytest.raises(ValueError, match="at least two"):
        BalloonTrajectory("x", [Fix.from_degrees(LAUNCH, 0.0, 0.0, 0.0)])


def test_duplicate_fixes_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        BalloonTrajectory("x", [Fix.from_degrees(LAUNCH, 0.0, 0.0, 0.0),
                                Fix.from_degrees(LAUNCH, 1.0, 1.0, 100.0)])


def test_telemetry_age_is_a_first_class_field():
    """Same reasoning as TLE epoch age: stale data looks fine and is not."""
    assert describe_telemetry_age(10.0).status == "fresh"
    assert describe_telemetry_age(90.0).status == "aging"
    assert describe_telemetry_age(600.0).status == "stale"
    assert "kilometres" in describe_telemetry_age(600.0).message


def test_a_telemetry_trajectory_reports_its_data_age():
    fixes = [Fix.from_degrees(LAUNCH + timedelta(seconds=30 * i),
                              12.97 + 0.001 * i, 77.59, 900.0 + 150.0 * i)
             for i in range(10)]
    live = BalloonTrajectory.from_fixes("live", fixes)
    assert live.predicted is False
    assert live.epoch_age(live.stop).status == "fresh"

    # A predicted flight says so instead of pretending to be fresh telemetry.
    predicted = BalloonTrajectory("p", fixes, predicted=True)
    assert "wind forecast" in predicted.epoch_age(predicted.stop).message


# --- the reuse ------------------------------------------------------------

def test_the_satellite_look_angle_engine_works_unchanged(flight, chase_car):
    angles = look_angles(flight.at(LAUNCH + timedelta(minutes=60)), chase_car)
    assert 0.0 <= float(angles.azimuth_deg[0]) < 360.0
    assert -90.0 <= float(angles.elevation_deg[0]) <= 90.0
    assert float(angles.range_km[0]) > 0.0
    assert math.isfinite(float(angles.range_rate_km_s[0]))


def test_the_satellite_link_sweep_works_unchanged(flight, chase_car):
    span = (flight.stop - flight.start).total_seconds()
    times = [flight.start + timedelta(seconds=span * i / 120) for i in range(121)]
    angles = look_angles(flight.at_many(times), chase_car)
    profile = sweep_look_angles(PRESETS["balloon-lora"](), angles)

    assert profile.margin_db.shape == (121,)
    assert profile.usable_windows
    assert "usable" in profile.summary()


def test_the_satellite_doppler_engine_works_unchanged(flight, chase_car):
    """A balloon has Doppler too -- just three orders of magnitude less."""
    span = (flight.stop - flight.start).total_seconds()
    times = [flight.start + timedelta(seconds=span * i / 200) for i in range(201)]
    angles = look_angles(flight.at_many(times), chase_car)
    curve = doppler_curve(angles, 434e6)

    # A balloon does tens of m/s, not km/s: tens of hertz, not tens of kHz.
    assert abs(curve.max_shift_hz) < 200.0
    assert "no tracking needed" in curve.channel_verdict(15e3)


def test_the_satellite_pass_finder_works_unchanged(flight):
    """Horizon crossings for a balloon, from the code that finds AOS and LOS."""
    from overpass.observe.passes import PassFinder

    distant = Station.from_degrees("distant site", 13.6, 78.9, 800.0,
                                   horizon=1.0)
    finder = PassFinder(flight, distant)
    passes = finder.find(flight.start, flight.stop,
                         coarse_step=timedelta(seconds=60), twilight=None)
    assert passes
    for p in passes:
        assert p.aos.time < p.los.time
        assert p.max_elevation.elevation_deg > 0.0


# --- radio horizon --------------------------------------------------------

def test_the_horizon_coefficient_is_root_two_r():
    """3.57 is geometric. The refracted 4/3-Earth value is 4.12, not 3.57."""
    earth_radius_m = 6371008.8
    assert GEOMETRIC_COEFFICIENT == pytest.approx(
        math.sqrt(2 * earth_radius_m) / 1000.0, rel=1e-4)
    assert REFRACTED_COEFFICIENT == pytest.approx(
        GEOMETRIC_COEFFICIENT * math.sqrt(4 / 3), rel=1e-4)


def test_the_number_that_surprises_people():
    """From 30 km the horizon is 618 km to sea level, 725 km to a plateau."""
    assert float(horizon_distance_km(30000.0)) == pytest.approx(618.0, rel=0.01)
    assert float(radio_horizon_km(900.0, 30000.0)) == pytest.approx(725.4,
                                                                    rel=0.01)
    # Refraction buys about 15% more.
    refracted = float(radio_horizon_km(900.0, 30000.0, k_factor=4 / 3))
    assert refracted / 725.4 == pytest.approx(math.sqrt(4 / 3), rel=0.01)


def test_radio_horizon_is_symmetric_in_its_two_altitudes():
    assert (float(radio_horizon_km(900.0, 30000.0))
            == pytest.approx(float(radio_horizon_km(30000.0, 900.0))))


def test_altitude_for_range_inverts_the_horizon():
    for range_km in (100.0, 300.0, 618.0):
        needed = altitude_for_range_km(range_km, 0.0)
        assert float(horizon_distance_km(needed)) == pytest.approx(range_km,
                                                                   rel=1e-6)
    # Already over the horizon from the ground station alone.
    assert altitude_for_range_km(50.0, 900.0) == 0.0


def test_negative_altitude_is_refused():
    with pytest.raises(ValueError, match="non-negative"):
        horizon_distance_km(-10.0)


def test_the_pocket_formula_agrees_with_the_exact_geometry(flight, chase_car):
    """The rule of thumb is a rule of thumb; the ellipsoid is the answer."""
    at_burst = flight.burst_time
    comparison = compare_with_exact(chase_car, flight, at_burst)
    assert comparison.in_sight_exact
    assert comparison.agrees
    assert comparison.range_km < comparison.geometric_horizon_km
    assert "in sight" in str(comparison)


# --- the chase view -------------------------------------------------------

def test_chase_profile_reports_what_a_chase_team_needs(flight, chase_car):
    profile = chase_profile(flight, chase_car, link=PRESETS["balloon-lora"](),
                            samples=200)

    assert profile.max_range_km > 10.0
    assert 0.0 < profile.visible_fraction <= 1.0
    assert profile.link is not None
    text = profile.summary()
    assert "radio horizon at burst" in text
    assert "geometric" in text and "refraction" in text


def test_the_payload_sets_below_the_horizon_before_it_lands(flight, chase_car):
    """The real chase problem: the last few kilometres, not the range."""
    profile = chase_profile(flight, chase_car, samples=300)
    sets = [t for t, kind in profile.horizon_crossings if kind == "sets"]
    assert sets, "expected the payload to drop below the mask during descent"
    assert sets[-1] < flight.stop
    # ...and it is descent that does it, not distance.
    assert flight.altitude_m(sets[-1]) < flight.apogee[1] / 2


def test_drive_brief_is_readable(flight, chase_car):
    profile = chase_profile(flight, chase_car, link=PRESETS["balloon-lora"](),
                            samples=200)
    text = profile.drive_brief(LAUNCH + timedelta(minutes=100))
    assert "bearing" in text
    assert "landing predicted" in text
    assert "minutes until landing" in text


def test_snapshot_names_the_flight_phase(flight, chase_car):
    profile = chase_profile(flight, chase_car, samples=120)
    ascending = profile.snapshot(LAUNCH + timedelta(minutes=30))
    descending = profile.snapshot(flight.burst_time + timedelta(minutes=10))
    assert ascending.phase == "ascending"
    assert descending.phase == "descending"
    assert ascending.compass in ("N", "NNE", "NE", "ENE", "E", "ESE", "SE",
                                 "SSE", "S", "SSW", "SW", "WSW", "W", "WNW",
                                 "NW", "NNW")


def test_best_chase_position_prefers_more_usable_link_time(flight):
    candidates = [
        Station.from_degrees("launch site", *LAUNCH_SITE[:2],
                             LAUNCH_SITE[2], horizon=1.0),
        Station.from_degrees("downrange", 13.02, 78.18, 800.0, horizon=1.0),
        Station.from_degrees("far away", 20.0, 85.0, 100.0, horizon=1.0),
    ]
    chosen, profile = best_chase_position(flight, candidates,
                                          link=PRESETS["balloon-lora"](),
                                          samples=120)
    assert chosen.name != "far away"
    assert profile.link is not None


def test_best_chase_position_needs_candidates(flight):
    with pytest.raises(ValueError, match="no candidate"):
        best_chase_position(flight, [])
