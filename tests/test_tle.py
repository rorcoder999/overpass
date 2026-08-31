"""TLE parser tests.

The reference element set is the CelesTrak documentation ISS example, which is
useful precisely because it has a negative first derivative and a negative
BSTAR -- the two fields most often mangled by a whitespace-splitting parser.
"""

import math
from datetime import datetime, timedelta, timezone

import pytest

from overpass.ingest.elements import ChecksumError, ElementParseError, MeanElements
from overpass.ingest.tle import (
    encode_alpha5,
    parse_catalog_number,
    parse_epoch,
    parse_implied_decimal,
    parse_tle,
    parse_tle_file,
    parse_tle_file_report,
    tle_checksum,
)

ISS_L1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
ISS_L2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"

TWO_PI = 2.0 * math.pi
MINUTES_PER_DAY = 1440.0


def test_every_field_of_a_known_element_set():
    el = parse_tle(ISS_L1, ISS_L2, "ISS (ZARYA)")

    assert el.norad_id == 25544
    assert el.name == "ISS (ZARYA)"
    assert el.classification == "U"
    assert el.intl_designator == "98067A"
    assert el.ephemeris_type == 0
    assert el.element_set_number == 292
    assert el.rev_number_at_epoch == 56353
    assert el.source == "tle"

    # Epoch 08264.51782528 -> 2008, day-of-year 264 plus 0.51782528 of a day.
    expected_epoch = (datetime(2008, 1, 1, tzinfo=timezone.utc)
                      + timedelta(days=264.51782528 - 1))
    assert el.epoch == expected_epoch
    assert el.epoch.tzinfo is timezone.utc
    assert el.epoch.year == 2008 and el.epoch.month == 9 and el.epoch.day == 20

    assert el.inclination_deg == pytest.approx(51.6416)
    assert el.raan_deg == pytest.approx(247.4627)
    assert el.eccentricity == pytest.approx(0.0006703)
    assert el.arg_perigee_deg == pytest.approx(130.5360)
    assert el.mean_anomaly_deg == pytest.approx(325.0288)
    assert el.revs_per_day == pytest.approx(15.72125391)

    # Angles are radians internally.
    assert el.inclination == pytest.approx(math.radians(51.6416))
    assert el.mean_motion == pytest.approx(15.72125391 * TWO_PI / MINUTES_PER_DAY)

    # ' -11606-4' is -0.11606e-4, not -11606 and not -1.1606.
    assert el.bstar == pytest.approx(-1.1606e-5)
    # ndot/2 as carried in the file, converted to rad/min^2.
    assert el.mean_motion_dot == pytest.approx(-0.00002182 * TWO_PI / MINUTES_PER_DAY ** 2)
    assert el.mean_motion_ddot == 0.0

    assert el.period_minutes == pytest.approx(1440.0 / 15.72125391)


def test_eccentricity_leading_decimal_is_implied():
    el = parse_tle(ISS_L1, ISS_L2)
    # The field reads '0006703'. Reading it as an integer or as 0.6703 are the
    # two ways this goes wrong.
    assert el.eccentricity == pytest.approx(0.0006703)
    assert 0.0 <= el.eccentricity < 1.0


@pytest.mark.parametrize("field,expected", [
    (" 11606-4", 1.1606e-5),
    ("-11606-4", -1.1606e-5),
    (" 00000-0", 0.0),
    (" 00000+0", 0.0),
    (" 28098-4", 2.8098e-5),
    (" 13519-0", 0.13519),
    ("-30915-6", -3.0915e-7),
    ("        ", 0.0),
])
def test_implied_decimal_exponential_fields(field, expected):
    got = parse_implied_decimal(field, "bstar", line=1, columns=(54, 61))
    assert got == pytest.approx(expected, abs=1e-18)


def test_checksum_of_a_good_line():
    assert tle_checksum(ISS_L1) == int(ISS_L1[68])
    assert tle_checksum(ISS_L2) == int(ISS_L2[68])


def test_bad_checksum_is_rejected_loudly(fixtures):
    text = (fixtures / "bad_checksum.tle").read_text()
    with pytest.raises(ChecksumError) as excinfo:
        parse_tle_file(text)
    assert "checksum" in str(excinfo.value)
    assert "columns 69-69" in str(excinfo.value)


def test_bad_checksum_can_be_waived_explicitly(fixtures):
    text = (fixtures / "bad_checksum.tle").read_text()
    sets = parse_tle_file(text, verify_checksum=False)
    assert sets[0].norad_id == 25544


def test_mismatched_catalogue_numbers_are_rejected(fixtures):
    text = (fixtures / "mismatched_ids.tle").read_text()
    with pytest.raises(ElementParseError) as excinfo:
        parse_tle_file(text)
    assert "not two lines of the same element set" in str(excinfo.value)


def test_parse_errors_name_the_field_and_column():
    broken = ISS_L2[:26] + "00067O3" + ISS_L2[33:]
    broken = broken[:68] + str(tle_checksum(broken))
    with pytest.raises(ElementParseError) as excinfo:
        parse_tle(ISS_L1, broken)
    msg = str(excinfo.value)
    assert "eccentricity" in msg
    assert "columns 27-33" in msg
    assert "line 2" in msg


def test_short_line_is_rejected():
    with pytest.raises(ElementParseError) as excinfo:
        parse_tle(ISS_L1[:50], ISS_L2)
    assert "69 columns" in str(excinfo.value)


# --- Alpha-5 --------------------------------------------------------------

@pytest.mark.parametrize("field,value", [
    ("25544", 25544),
    ("00005", 5),
    ("A0000", 100000),
    ("B1234", 111234),
    ("T2039", 272039),
    ("Z9999", 339999),
])
def test_alpha5_decoding(field, value):
    assert parse_catalog_number(field, line=1, columns=(3, 7)) == value
    assert encode_alpha5(value) == field


@pytest.mark.parametrize("bad", ["I0000", "O0000", "!1234", "A123"])
def test_alpha5_rejects_ambiguous_and_malformed(bad):
    with pytest.raises(ElementParseError):
        parse_catalog_number(bad, line=1, columns=(3, 7))


def test_alpha5_fixture_round_trips(fixtures):
    el = parse_tle_file((fixtures / "alpha5.tle").read_text())[0]
    assert el.norad_id == 272039
    assert encode_alpha5(el.norad_id) == "T2039"


# --- epoch ----------------------------------------------------------------

@pytest.mark.parametrize("yy,expected_year", [
    ("57", 1957),   # pivot: Sputnik year and later are 1900s
    ("99", 1999),
    ("00", 2000),
    ("56", 2056),
])
def test_two_digit_year_pivot(yy, expected_year):
    assert parse_epoch(yy, " 001.00000000").year == expected_year


def test_epoch_day_out_of_range_is_rejected():
    with pytest.raises(ElementParseError) as excinfo:
        parse_epoch("24", " 400.00000000")
    assert "day-of-year" in str(excinfo.value)


def test_epoch_age_is_reported_and_banded():
    el = parse_tle(ISS_L1, ISS_L2)
    at = el.epoch + timedelta(days=1)
    assert el.epoch_age_days(at) == pytest.approx(1.0)
    assert el.epoch_age_status(at) == "fresh"
    assert el.epoch_age_status(el.epoch + timedelta(days=4)) == "aging"
    assert el.epoch_age_status(el.epoch + timedelta(days=9)) == "stale"


def test_naive_datetime_is_refused():
    el = parse_tle(ISS_L1, ISS_L2)
    with pytest.raises(ValueError):
        el.epoch_age_days(datetime(2008, 9, 21))


# --- catalogue files ------------------------------------------------------

def test_named_three_line_file(fixtures):
    sets = parse_tle_file((fixtures / "iss.tle").read_text())
    assert len(sets) == 1
    assert sets[0].name == "ISS (ZARYA)"


def test_vallado_verification_file_parses_completely(fixtures):
    """Every real element set in Vallado's file must parse, comments and all.

    This file is deliberately nasty: blank international designators, an
    eccentricity of 0.9950000, ndot of .99999999, negative BSTARs, and '#'
    comment lines interleaved with the data.

    It is also a live demonstration that the checksum matters. Three entries
    (33333/33334/33335) are synthetic error-code cases whose catalogue numbers
    were edited by hand without restamping the checksum, so they are genuinely
    corrupt lines sitting in the canonical reference file. Rejecting exactly
    those three and no others is the assertion.
    """
    text = (fixtures / "SGP4-VER.TLE").read_text()
    sets, errors = parse_tle_file_report(text, skip_bad=True)
    assert len(sets) == 30
    assert all(isinstance(s, MeanElements) for s in sets)
    assert [type(e).__name__ for e in errors] == ["ChecksumError"] * 3
    assert all("3333" in (e.raw or "") for e in errors)

    by_id = {s.norad_id: s for s in sets}
    assert 5 in by_id and 11801 in by_id and 28872 in by_id

    # Blank international designator field must not break the parse.
    assert by_id[11801].intl_designator == ""
    # Sub-orbital decay case with a large positive ndot.
    assert by_id[28872].mean_motion_dot > 0.0
    # Deep-space, highly eccentric.
    assert by_id[23333].eccentricity == pytest.approx(0.9728298)
    # Waiving the checksum recovers the three hand-edited entries.
    lenient, _ = parse_tle_file_report(text, verify_checksum=False, skip_bad=True)
    assert len(lenient) == 33
    assert {s.norad_id for s in lenient} - {s.norad_id for s in sets} == {
        33333, 33334, 33335}


def test_skip_bad_reports_rather_than_swallows(fixtures):
    good = (fixtures / "iss.tle").read_text()
    bad = (fixtures / "bad_checksum.tle").read_text()
    sets, errors = parse_tle_file_report(good + bad, skip_bad=True)
    assert len(sets) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], ChecksumError)
