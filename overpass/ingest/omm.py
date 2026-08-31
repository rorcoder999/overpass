"""CCSDS Orbit Mean-Elements Message (OMM) ingest, JSON and XML.

OMM carries exactly the same SGP4 mean elements as a TLE without the 69-column
straitjacket: no two-digit year, no implied decimals, no 5-digit catalogue
number limit. It is where the ecosystem is going, so it is a first-class input
here rather than a bolt-on.

Both parsers reduce to a flat ``{FIELD_NAME: text}`` dict and then run through
one field mapper, so JSON and XML cannot drift apart. Angles arrive in degrees
and mean motion in rev/day, exactly as in a TLE; the conversion to the internal
radian/minute units is the same code path.

Reference: CCSDS 502.0-B-3, *Orbit Data Messages*, section 4 (OMM).
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping

from .elements import ElementParseError, MeanElements

TWO_PI = 2.0 * math.pi
MINUTES_PER_DAY = 1440.0

#: Fields that must be present for the element set to be usable by SGP4.
REQUIRED = ("EPOCH", "MEAN_MOTION", "ECCENTRICITY", "INCLINATION",
            "RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY")


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_epoch(text: str) -> datetime:
    """Parse a CCSDS epoch into timezone-aware UTC.

    Accepts calendar form (``2024-03-01T12:00:00.000Z``) and day-of-year form
    (``2024-061T12:00:00.000``). CCSDS epochs are UTC by definition, so a
    missing offset means UTC rather than local time.
    """
    raw = text.strip()
    if not raw:
        raise ElementParseError("EPOCH", "empty")
    s = raw.rstrip("Zz") if raw[-1] in "Zz" else raw

    # Python's fromisoformat only takes 3 or 6 fractional digits.
    s = re.sub(r"(\.\d{6})\d+", r"\1", s)

    doy = re.fullmatch(r"(\d{4})-(\d{3})T(.+)", s)
    if doy:
        year, day_of_year, time_part = doy.groups()
        try:
            hh, mm, ss = time_part.split(":")
            seconds = float(ss)
        except ValueError as exc:
            raise ElementParseError("EPOCH", "unparseable day-of-year epoch",
                                    raw=raw) from exc
        return (datetime(int(year), 1, 1, tzinfo=timezone.utc)
                + timedelta(days=int(day_of_year) - 1, hours=int(hh),
                            minutes=int(mm), seconds=seconds))

    try:
        dt = datetime.fromisoformat(s)
    except ValueError as exc:
        raise ElementParseError("EPOCH", "not an ISO-8601 or day-of-year epoch",
                                raw=raw) from exc
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _num(fields: Mapping[str, Any], key: str, default: float | None = None) -> float:
    if key not in fields or fields[key] in (None, ""):
        if default is not None:
            return default
        raise ElementParseError(key, "missing from OMM")
    try:
        return float(fields[key])
    except (TypeError, ValueError) as exc:
        raise ElementParseError(key, "not a number", raw=str(fields[key])) from exc


def _int(fields: Mapping[str, Any], key: str, default: int = 0) -> int:
    if key not in fields or fields[key] in (None, ""):
        return default
    try:
        return int(float(fields[key]))
    except (TypeError, ValueError) as exc:
        raise ElementParseError(key, "not an integer", raw=str(fields[key])) from exc


def elements_from_fields(fields: Mapping[str, Any], *, source: str) -> MeanElements:
    """Build :class:`MeanElements` from a flat OMM field mapping."""
    missing = [k for k in REQUIRED if k not in fields or fields[k] in (None, "")]
    if missing:
        raise ElementParseError(", ".join(missing), "required OMM field(s) missing")

    ref_frame = str(fields.get("REF_FRAME", "TEME")).upper()
    if ref_frame not in ("TEME", ""):
        raise ElementParseError(
            "REF_FRAME",
            f"OMM declares {ref_frame!r}; SGP4 mean elements are only meaningful "
            "in TEME and this ingest path will not silently reinterpret them")
    mean_theory = str(fields.get("MEAN_ELEMENT_THEORY", "SGP4")).upper()
    if mean_theory not in ("SGP4", "SGP4-XP", "DSST", ""):
        raise ElementParseError(
            "MEAN_ELEMENT_THEORY",
            f"unsupported theory {mean_theory!r}; this tool propagates SGP4/SDP4 only")

    return MeanElements(
        norad_id=_int(fields, "NORAD_CAT_ID", 0),
        epoch=parse_epoch(str(fields["EPOCH"])),
        inclination=math.radians(_num(fields, "INCLINATION")),
        raan=math.radians(_num(fields, "RA_OF_ASC_NODE")),
        eccentricity=_num(fields, "ECCENTRICITY"),
        arg_perigee=math.radians(_num(fields, "ARG_OF_PERICENTER")),
        mean_anomaly=math.radians(_num(fields, "MEAN_ANOMALY")),
        mean_motion=_num(fields, "MEAN_MOTION") * TWO_PI / MINUTES_PER_DAY,
        bstar=_num(fields, "BSTAR", 0.0),
        mean_motion_dot=_num(fields, "MEAN_MOTION_DOT", 0.0) * TWO_PI / MINUTES_PER_DAY ** 2,
        mean_motion_ddot=_num(fields, "MEAN_MOTION_DDOT", 0.0) * TWO_PI / MINUTES_PER_DAY ** 3,
        name=(str(fields["OBJECT_NAME"]).strip() or None) if fields.get("OBJECT_NAME") else None,
        classification=str(fields.get("CLASSIFICATION_TYPE", "U")).strip() or "U",
        intl_designator=str(fields.get("OBJECT_ID", "")).strip(),
        ephemeris_type=_int(fields, "EPHEMERIS_TYPE", 0),
        element_set_number=_int(fields, "ELEMENT_SET_NO", 0),
        rev_number_at_epoch=_int(fields, "REV_AT_EPOCH", 0),
        source=source,
    )


def parse_omm_json(text: str | bytes) -> list[MeanElements]:
    """Parse OMM JSON: either one object or an array of them (CelesTrak GP API)."""
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ElementParseError("document", f"invalid JSON: {exc.msg}") from exc
    records: Iterable[Any] = doc if isinstance(doc, list) else [doc]
    out = []
    for rec in records:
        if not isinstance(rec, dict):
            raise ElementParseError("document", "expected OMM objects, got "
                                                f"{type(rec).__name__}")
        fields = {str(k).upper(): v for k, v in rec.items()}
        out.append(elements_from_fields(fields, source="omm-json"))
    return out


def parse_omm_xml(text: str | bytes) -> list[MeanElements]:
    """Parse OMM XML, both the bare ``<omm>`` form and an ``<ndm>`` wrapper.

    Each ``<segment>`` is one object. Within a segment every leaf element is
    flattened into the field mapping regardless of whether it sits under
    ``metadata``, ``meanElements`` or ``tleParameters``, because the CCSDS
    nesting carries no information this parser needs.
    """
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ElementParseError("document", f"invalid XML: {exc}") from exc

    segments = [el for el in root.iter() if _strip_ns(el.tag) == "segment"]
    if not segments:
        # A bare <meanElements>-bearing fragment with no <segment> wrapper.
        segments = [root]

    out = []
    for segment in segments:
        fields: dict[str, Any] = {}
        for el in segment.iter():
            if len(el) == 0 and el.text and el.text.strip():
                fields[_strip_ns(el.tag).upper()] = el.text.strip()
        out.append(elements_from_fields(fields, source="omm-xml"))
    return out


def parse_omm(text: str | bytes) -> list[MeanElements]:
    """Sniff JSON vs XML and dispatch."""
    probe = text.decode("utf-8", "replace") if isinstance(text, bytes) else text
    head = probe.lstrip()[:1]
    if head in ("{", "["):
        return parse_omm_json(probe)
    if head == "<":
        return parse_omm_xml(probe)
    raise ElementParseError("document", "does not look like OMM JSON or XML",
                            raw=probe[:40])
