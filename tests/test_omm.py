"""OMM ingest tests.

The load-bearing assertion is the last one: a TLE and an OMM describing the
same object must produce identical :class:`MeanElements`. If that holds,
everything downstream of ingest genuinely is format-agnostic.
"""

import math
from datetime import datetime, timezone

import pytest

from overpass.ingest.elements import ElementParseError
from overpass.ingest.omm import parse_epoch, parse_omm, parse_omm_json, parse_omm_xml
from overpass.ingest.tle import parse_tle_file


def test_json_fields(fixtures):
    el = parse_omm_json((fixtures / "iss_omm.json").read_text())[0]
    assert el.norad_id == 25544
    assert el.name == "ISS (ZARYA)"
    assert el.intl_designator == "1998-067A"
    assert el.source == "omm-json"
    assert el.inclination_deg == pytest.approx(51.6416)
    assert el.revs_per_day == pytest.approx(15.72125391)
    assert el.bstar == pytest.approx(-1.1606e-5)
    assert el.rev_number_at_epoch == 56353


def test_xml_fields_match_json(fixtures):
    from_json = parse_omm_json((fixtures / "iss_omm.json").read_text())[0]
    from_xml = parse_omm_xml((fixtures / "iss_omm.xml").read_text())[0]
    # Everything but the provenance tag must agree.
    assert from_xml.source == "omm-xml"
    for field in ("norad_id", "epoch", "inclination", "raan", "eccentricity",
                  "arg_perigee", "mean_anomaly", "mean_motion", "bstar",
                  "mean_motion_dot", "mean_motion_ddot", "name",
                  "intl_designator", "rev_number_at_epoch"):
        want, got = getattr(from_json, field), getattr(from_xml, field)
        if isinstance(want, float):
            assert got == pytest.approx(want, rel=1e-12, abs=1e-18), field
        else:
            assert got == want, field


def test_tle_and_omm_agree_for_the_same_object(fixtures):
    """The whole point of supporting both formats."""
    from_tle = parse_tle_file((fixtures / "iss.tle").read_text())[0]
    from_omm = parse_omm_json((fixtures / "iss_omm.json").read_text())[0]

    assert from_omm.norad_id == from_tle.norad_id
    assert from_omm.name == from_tle.name
    assert from_omm.rev_number_at_epoch == from_tle.rev_number_at_epoch
    assert from_omm.element_set_number == from_tle.element_set_number

    # The TLE epoch is a truncated day fraction, so the two agree to well
    # under the microsecond the fraction can express.
    assert abs((from_omm.epoch - from_tle.epoch).total_seconds()) < 1e-3

    for field in ("inclination", "raan", "eccentricity", "arg_perigee",
                  "mean_anomaly", "mean_motion", "bstar", "mean_motion_dot",
                  "mean_motion_ddot"):
        assert getattr(from_omm, field) == pytest.approx(
            getattr(from_tle, field), rel=1e-12, abs=1e-18), field


def test_sniffing_dispatches_on_content(fixtures):
    assert parse_omm((fixtures / "iss_omm.json").read_text())[0].source == "omm-json"
    assert parse_omm((fixtures / "iss_omm.xml").read_text())[0].source == "omm-xml"
    with pytest.raises(ElementParseError):
        parse_omm("MEAN_MOTION = 15.7\n")


@pytest.mark.parametrize("text,expected", [
    ("2024-03-01T12:00:00Z", datetime(2024, 3, 1, 12, tzinfo=timezone.utc)),
    ("2024-03-01T12:00:00", datetime(2024, 3, 1, 12, tzinfo=timezone.utc)),
    ("2024-03-01T12:00:00.500000", datetime(2024, 3, 1, 12, 0, 0, 500000,
                                            tzinfo=timezone.utc)),
    ("2024-061T12:00:00.000", datetime(2024, 3, 1, 12, tzinfo=timezone.utc)),
    ("2024-03-01T12:00:00.1234567", datetime(2024, 3, 1, 12, 0, 0, 123456,
                                             tzinfo=timezone.utc)),
])
def test_epoch_forms(text, expected):
    assert parse_epoch(text) == expected


def test_epoch_is_always_timezone_aware(fixtures):
    el = parse_omm_json((fixtures / "iss_omm.json").read_text())[0]
    assert el.epoch.tzinfo is not None
    assert el.epoch.utcoffset().total_seconds() == 0.0


def test_missing_required_field_is_named():
    with pytest.raises(ElementParseError) as excinfo:
        parse_omm_json('{"OBJECT_NAME": "X", "EPOCH": "2024-01-01T00:00:00"}')
    assert "MEAN_MOTION" in str(excinfo.value)


def test_non_teme_reference_frame_is_refused():
    """SGP4 mean elements only mean anything in TEME; refuse to reinterpret."""
    doc = ('{"EPOCH":"2024-01-01T00:00:00","MEAN_MOTION":15.5,'
           '"ECCENTRICITY":0.001,"INCLINATION":51.6,"RA_OF_ASC_NODE":10,'
           '"ARG_OF_PERICENTER":20,"MEAN_ANOMALY":30,"REF_FRAME":"EME2000"}')
    with pytest.raises(ElementParseError) as excinfo:
        parse_omm_json(doc)
    assert "TEME" in str(excinfo.value)


def test_array_of_objects_is_the_celestrak_gp_shape():
    doc = ('[{"EPOCH":"2024-01-01T00:00:00","MEAN_MOTION":15.5,'
           '"ECCENTRICITY":0.001,"INCLINATION":51.6,"RA_OF_ASC_NODE":10,'
           '"ARG_OF_PERICENTER":20,"MEAN_ANOMALY":30,"NORAD_CAT_ID":1},'
           '{"EPOCH":"2024-01-01T00:00:00","MEAN_MOTION":14.0,'
           '"ECCENTRICITY":0.002,"INCLINATION":98.0,"RA_OF_ASC_NODE":11,'
           '"ARG_OF_PERICENTER":21,"MEAN_ANOMALY":31,"NORAD_CAT_ID":2}]')
    els = parse_omm_json(doc)
    assert [e.norad_id for e in els] == [1, 2]
    assert els[1].inclination == pytest.approx(math.radians(98.0))
