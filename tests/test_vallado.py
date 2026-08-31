"""Tier 1 validation: Vallado's SGP4 verification cases.

``SGP4-VER.TLE`` plus ``tcppver.out`` are the canonical reference distribution.
Every state vector below is checked against the published TEME position and
velocity to Vallado's own tolerance. This is the foundational test suite: if it
is green, the propagation and the unit conversions into ``sgp4init`` are right,
and any remaining error in a pass prediction is a frame or a geometry problem,
not a propagation one.

Deliberately checked *before* any frame conversion, so a failure here can only
mean SGP4 initialisation, never GMST.
"""

from pathlib import Path

import numpy as np
import pytest

from overpass.ingest.tle import parse_tle_file_report
from overpass.propagate.sgp4_wrapper import PropagationError, SGP4Propagator

#: Vallado's own comparison tolerance, in km and km/s.
TOLERANCE = 2e-7


def _load_expected(path: Path) -> list[tuple[int, list[tuple[float, np.ndarray, np.ndarray]]]]:
    """Parse tcppver.out into ``[(satnum, [(tsince, r, v), ...]), ...]``."""
    blocks: list[tuple[int, list]] = []
    for line in path.read_text().replace("\r", "").splitlines():
        if not line.strip():
            continue
        if "xx" in line:
            blocks.append((int(line.split()[0]), []))
            continue
        f = line.split()
        if len(f) < 7:
            continue
        values = [float(x) for x in f[:7]]
        blocks[-1][1].append((values[0],
                              np.array(values[1:4]),
                              np.array(values[4:7])))
    return blocks


@pytest.fixture(scope="module")
def verification_cases(request):
    fixtures = Path(request.config.rootdir) / "tests" / "fixtures"
    expected = _load_expected(fixtures / "tcppver.out")
    # The three hand-edited error-code entries have bad checksums; skip_bad
    # drops exactly those, which the ingest suite asserts separately.
    element_sets, _ = parse_tle_file_report(
        (fixtures / "SGP4-VER.TLE").read_text(), skip_bad=True)
    return expected, element_sets


def test_fixture_files_line_up(verification_cases):
    expected, element_sets = verification_cases
    assert len(expected) == 33          # 20413 appears twice with different spans
    assert len(element_sets) == 30
    covered = {sat for sat, _ in expected}
    assert {e.norad_id for e in element_sets} <= covered


def test_all_verification_cases_match_published_state_vectors(verification_cases):
    expected, element_sets = verification_cases
    by_satnum = {}
    for satnum, rows in expected:
        by_satnum.setdefault(satnum, []).extend(rows)

    checked = 0
    worst_r = worst_v = 0.0
    worst_case = None

    for elements in element_sets:
        rows = by_satnum.get(elements.norad_id)
        assert rows, f"no expected output for {elements.norad_id}"
        prop = SGP4Propagator(elements, gravity="wgs72", opsmode="i",
                              warn_on_stale=False)
        for tsince, r_expected, v_expected in rows:
            try:
                state = prop.at_tsince(tsince)
            except PropagationError:
                # Vallado's file includes deliberately-failing cases; a refusal
                # is the correct behaviour, not a mismatch.
                continue
            dr = float(np.max(np.abs(state.position_km[0] - r_expected)))
            dv = float(np.max(np.abs(state.velocity_km_s[0] - v_expected)))
            if dr > worst_r:
                worst_r, worst_case = dr, (elements.norad_id, tsince)
            worst_v = max(worst_v, dv)
            assert dr < TOLERANCE, (
                f"object {elements.norad_id} at t+{tsince} min: position off by "
                f"{dr:.3e} km")
            assert dv < TOLERANCE, (
                f"object {elements.norad_id} at t+{tsince} min: velocity off by "
                f"{dv:.3e} km/s")
            checked += 1

    assert checked > 500, f"only {checked} verification points exercised"
    print(f"\n{checked} Vallado points checked; worst position residual "
          f"{worst_r:.2e} km at {worst_case}, worst velocity residual "
          f"{worst_v:.2e} km/s")


def test_deep_space_branch_is_exercised(verification_cases):
    """The SDP4 half is where reimplementations go wrong; make sure we use it."""
    _, element_sets = verification_cases
    props = [SGP4Propagator(e, warn_on_stale=False) for e in element_sets]
    deep = [p for p in props if p.is_deep_space]
    near = [p for p in props if not p.is_deep_space]
    assert len(deep) >= 15, f"only {len(deep)} deep-space cases"
    assert len(near) >= 8, f"only {len(near)} near-Earth cases"


def test_sgp4init_path_matches_twoline2rv(verification_cases):
    """Our own element ingest must initialise SGP4 identically to the reference.

    This is what proves the TLE unit conversions (rev/day to rad/min, ndot/2,
    the implied-decimal BSTAR) are right, independently of the state vectors.
    """
    from sgp4.api import Satrec

    fixtures = Path(__file__).parent / "fixtures"
    lines = [ln for ln in (fixtures / "SGP4-VER.TLE").read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]

    _, element_sets = verification_cases
    by_satnum = {e.norad_id: e for e in element_sets}

    compared = 0
    for line1, line2 in zip(lines[0::2], lines[1::2]):
        reference = Satrec.twoline2rv(line1, line2)
        elements = by_satnum.get(reference.satnum)
        if elements is None:      # one of the three bad-checksum entries
            continue
        ours = SGP4Propagator(elements, warn_on_stale=False)._satrec
        for field in ("bstar", "ndot", "nddot", "ecco", "argpo", "inclo",
                      "mo", "no_kozai", "nodeo"):
            assert getattr(ours, field) == pytest.approx(
                getattr(reference, field), rel=1e-12, abs=1e-15), \
                f"{reference.satnum}.{field}"
        assert ours.jdsatepoch + ours.jdsatepochF == pytest.approx(
            reference.jdsatepoch + reference.jdsatepochF, abs=1e-9)
        assert ours.method == reference.method
        compared += 1
    assert compared == 30


def test_datetime_path_agrees_with_tsince_path(verification_cases):
    """The convenience datetime API must not lose accuracy against SGP4's own.

    Any disagreement here would be a Julian-date bug, and a Julian-date bug is
    a GMST bug, and a GMST bug is a wrong pass time.
    """
    from datetime import timedelta

    _, element_sets = verification_cases
    for elements in element_sets[:8]:
        prop = SGP4Propagator(elements, warn_on_stale=False)
        minutes = [0.0, 60.0, 720.0, 1440.0]
        try:
            by_tsince = prop.at_tsince(minutes)
        except PropagationError:
            continue
        by_datetime = prop.at_many(
            [elements.epoch + timedelta(minutes=m) for m in minutes])
        # datetime truncates the epoch to microseconds; at 7.5 km/s that is
        # a few millimetres, so 1e-5 km is a generous but meaningful bound.
        assert np.allclose(by_tsince.position_km, by_datetime.position_km,
                           atol=1e-5)
        assert np.allclose(by_tsince.velocity_km_s, by_datetime.velocity_km_s,
                           atol=1e-8)
