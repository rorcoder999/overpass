"""Fixed-column TLE parser.

The TLE is a punched-card format. Fields are defined by *column position*, and
several of them can legitimately contain a space where a naive whitespace split
would break: the epoch/ndot boundary, a blank-signed BSTAR, an unpadded launch
piece. Splitting on whitespace works for most element sets and then silently
produces a wrong orbit for the rest, which is worse than failing. So: slices,
with the 1-indexed column spans named in every error message.

References for the layout: CelesTrak "FAQ: Two-Line Element Set Format" and
Vallado, *Fundamentals of Astrodynamics and Applications*, appendix B.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone

from .elements import ElementParseError, ChecksumError, MeanElements

TWO_PI = 2.0 * math.pi
MINUTES_PER_DAY = 1440.0

#: Alpha-5 catalogue-number alphabet: 'I' and 'O' are omitted because they are
#: too easily confused with 1 and 0 in a fixed-width numeric field.
_ALPHA5 = "ABCDEFGHJKLMNPQRSTUVWXYZ"
_ALPHA5_VALUE = {ch: 10 + i for i, ch in enumerate(_ALPHA5)}

# 1-indexed (start, end) inclusive column spans, used for slicing and errors.
L1_SPANS = {
    "line_number":        (1, 1),
    "norad_id":           (3, 7),
    "classification":     (8, 8),
    "intl_designator":    (10, 17),
    "epoch_year":         (19, 20),
    "epoch_day":          (21, 32),
    "mean_motion_dot":    (34, 43),
    "mean_motion_ddot":   (45, 52),
    "bstar":              (54, 61),
    "ephemeris_type":     (63, 63),
    "element_set_number": (65, 68),
    "checksum":           (69, 69),
}
L2_SPANS = {
    "line_number":        (1, 1),
    "norad_id":           (3, 7),
    "inclination":        (9, 16),
    "raan":               (18, 25),
    "eccentricity":       (27, 33),
    "arg_perigee":        (35, 42),
    "mean_anomaly":       (44, 51),
    "mean_motion":        (53, 63),
    "rev_number":         (64, 68),
    "checksum":           (69, 69),
}


def _slice(line: str, span: tuple[int, int]) -> str:
    start, end = span
    return line[start - 1:end]


def tle_checksum(line: str) -> int:
    """Modulo-10 checksum over columns 1-68: digits sum as themselves, '-' as 1."""
    total = 0
    for ch in line[:68]:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return total % 10


def _verify_checksum(line: str, line_no: int) -> None:
    field = _slice(line, L1_SPANS["checksum"])
    if not field.isdigit():
        raise ChecksumError("checksum", "checksum column is not a digit",
                            line=line_no, columns=(69, 69), raw=field)
    expected = tle_checksum(line)
    if int(field) != expected:
        raise ChecksumError(
            "checksum", f"stored {field} but computed {expected}",
            line=line_no, columns=(69, 69), raw=line)


def parse_catalog_number(field: str, *, line: int, columns: tuple[int, int]) -> int:
    """Decode a 5-character catalogue number, Alpha-5 aware.

    Plain numeric fields decode as themselves. Alpha-5 replaces the leading
    digit with a letter to reach 339999: 'A' means 10, ... 'Z' means 33, with
    'I' and 'O' skipped, and the value is ``letter * 10000 + last four digits``.
    """
    field = field.strip()
    if not field:
        raise ElementParseError("norad_id", "empty", line=line, columns=columns)
    if field.isdigit():
        return int(field)
    head, tail = field[0], field[1:]
    if head.upper() in _ALPHA5_VALUE and tail.isdigit() and len(tail) == 4:
        return _ALPHA5_VALUE[head.upper()] * 10000 + int(tail)
    raise ElementParseError(
        "norad_id",
        "not a 5-digit or Alpha-5 catalogue number ('I' and 'O' are not valid Alpha-5)",
        line=line, columns=columns, raw=field)


def encode_alpha5(norad_id: int) -> str:
    """Inverse of :func:`parse_catalog_number`, for writing TLEs back out."""
    if norad_id < 0:
        raise ValueError("catalogue number must be non-negative")
    if norad_id < 100000:
        return f"{norad_id:05d}"
    if norad_id > 339999:
        raise ValueError(f"{norad_id} exceeds the Alpha-5 range (339999)")
    head, tail = divmod(norad_id, 10000)
    return _ALPHA5[head - 10] + f"{tail:04d}"


def _parse_float(field: str, name: str, *, line: int, columns: tuple[int, int]) -> float:
    text = field.strip()
    if not text:
        raise ElementParseError(name, "empty", line=line, columns=columns, raw=field)
    try:
        return float(text)
    except ValueError as exc:
        raise ElementParseError(name, "not a decimal number",
                                line=line, columns=columns, raw=field) from exc


def _parse_int(field: str, name: str, *, line: int, columns: tuple[int, int],
               default: int | None = None) -> int:
    text = field.strip()
    if not text:
        if default is not None:
            return default
        raise ElementParseError(name, "empty", line=line, columns=columns, raw=field)
    try:
        return int(text)
    except ValueError as exc:
        raise ElementParseError(name, "not an integer",
                                line=line, columns=columns, raw=field) from exc


def parse_implied_decimal(field: str, name: str, *, line: int,
                          columns: tuple[int, int]) -> float:
    """Decode the TLE's implied-decimal exponential fields (BSTAR, nddot).

    A field of " 12345-3" means +0.12345e-3: the leading decimal point is
    implied, the exponent sign is mandatory, and the mantissa sign may be blank
    meaning positive. " 00000-0" and " 00000+0" are the idiomatic zeros.
    """
    text = field.strip()
    if not text:
        return 0.0
    m = re.fullmatch(r"([+-]?)(\d+)([+-])(\d)", text.replace(" ", ""))
    if m is None:
        # Some producers emit an explicit decimal point here; accept it rather
        # than reject an otherwise-valid element set.
        try:
            return float(text)
        except ValueError as exc:
            raise ElementParseError(
                name,
                "not an implied-decimal exponential field (expected e.g. ' 12345-3')",
                line=line, columns=columns, raw=field) from exc
    sign, mantissa, exp_sign, exp = m.groups()
    value = float("0." + mantissa) * 10.0 ** (int(exp) * (-1 if exp_sign == "-" else 1))
    return -value if sign == "-" else value


def _jd_at_year_start(year: int) -> float:
    """Julian date of January 1 of ``year`` at 00:00 UT. Always ends in .5."""
    y, m = year - 1, 13
    a = y // 100
    b = 2 - a + a // 4
    return (math.floor(365.25 * (y + 4716))
            + math.floor(30.6001 * (m + 1)) + 1 + b - 1524.5)


def parse_epoch(year_field: str, day_field: str, *, line: int = 1) -> datetime:
    """Decode the two-digit year and fractional day-of-year into UTC.

    The two-digit year pivots at 57: 57-99 are 1957-1999 (Sputnik onwards),
    00-56 are 2000-2056. That pivot is baked into the format and cannot be
    extended, which is one of several reasons OMM exists.
    """
    yy = _parse_int(year_field, "epoch_year", line=line, columns=L1_SPANS["epoch_year"])
    if not 0 <= yy <= 99:
        raise ElementParseError("epoch_year", "not a two-digit year",
                                line=line, columns=L1_SPANS["epoch_year"], raw=year_field)
    year = 1900 + yy if yy >= 57 else 2000 + yy

    day = _parse_float(day_field, "epoch_day", line=line, columns=L1_SPANS["epoch_day"])
    if not 1.0 <= day < 367.0:
        raise ElementParseError("epoch_day", "day-of-year outside [1, 367)",
                                line=line, columns=L1_SPANS["epoch_day"], raw=day_field)
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=day - 1.0)


def parse_epoch_jd(year_field: str, day_field: str, *,
                   line: int = 1) -> tuple[float, float]:
    """The same epoch as a (whole Julian day, fraction) pair, exactly.

    The TLE's decimal day-of-year is exact in a double; routing it through a
    ``datetime`` and back is not, because datetimes round to the microsecond.
    Keeping both means the human-facing epoch stays a datetime while SGP4 gets
    the full precision it was given.
    """
    yy = _parse_int(year_field, "epoch_year", line=line,
                    columns=L1_SPANS["epoch_year"])
    year = 1900 + yy if yy >= 57 else 2000 + yy
    day = _parse_float(day_field, "epoch_day", line=line,
                       columns=L1_SPANS["epoch_day"])
    whole = math.floor(day - 1.0)
    return _jd_at_year_start(year) + whole, (day - 1.0) - whole


def _check_line(line: str, expect: str, line_no: int, *, verify_checksum: bool) -> str:
    if line is None:
        raise ElementParseError("line", "missing", line=line_no)
    line = line.rstrip("\r\n")
    if len(line) < 69:
        raise ElementParseError(
            "line", f"expected at least 69 columns, got {len(line)}",
            line=line_no, raw=line)
    if line[0] != expect:
        raise ElementParseError("line_number",
                                "expected this line to start with " + repr(expect),
                                line=line_no, columns=(1, 1), raw=line[0])
    if verify_checksum:
        _verify_checksum(line, line_no)
    return line


def parse_tle(line1: str, line2: str, name: str | None = None, *,
              verify_checksum: bool = True) -> MeanElements:
    """Parse one TLE into :class:`MeanElements`.

    ``verify_checksum=False`` exists only for element sets from producers known
    to emit bad checksums; it is never the default.
    """
    line1 = _check_line(line1, "1", 1, verify_checksum=verify_checksum)
    line2 = _check_line(line2, "2", 2, verify_checksum=verify_checksum)

    norad1 = parse_catalog_number(_slice(line1, L1_SPANS["norad_id"]),
                                  line=1, columns=L1_SPANS["norad_id"])
    norad2 = parse_catalog_number(_slice(line2, L2_SPANS["norad_id"]),
                                  line=2, columns=L2_SPANS["norad_id"])
    if norad1 != norad2:
        raise ElementParseError(
            "norad_id",
            f"line 1 says {norad1} but line 2 says {norad2}; "
            "these are not two lines of the same element set",
            line=2, columns=L2_SPANS["norad_id"])

    classification = _slice(line1, L1_SPANS["classification"]).strip() or "U"
    intl_designator = _slice(line1, L1_SPANS["intl_designator"]).strip()
    epoch = parse_epoch(_slice(line1, L1_SPANS["epoch_year"]),
                        _slice(line1, L1_SPANS["epoch_day"]))
    epoch_jd, epoch_jd_fraction = parse_epoch_jd(
        _slice(line1, L1_SPANS["epoch_year"]), _slice(line1, L1_SPANS["epoch_day"]))

    # ndot/2 in rev/day^2 and nddot/6 in rev/day^3, both as carried in the file.
    ndot_rev = _parse_float(_slice(line1, L1_SPANS["mean_motion_dot"]),
                            "mean_motion_dot", line=1,
                            columns=L1_SPANS["mean_motion_dot"])
    nddot_rev = parse_implied_decimal(_slice(line1, L1_SPANS["mean_motion_ddot"]),
                                      "mean_motion_ddot", line=1,
                                      columns=L1_SPANS["mean_motion_ddot"])
    bstar = parse_implied_decimal(_slice(line1, L1_SPANS["bstar"]),
                                  "bstar", line=1, columns=L1_SPANS["bstar"])
    ephemeris_type = _parse_int(_slice(line1, L1_SPANS["ephemeris_type"]),
                                "ephemeris_type", line=1,
                                columns=L1_SPANS["ephemeris_type"], default=0)
    element_set_number = _parse_int(_slice(line1, L1_SPANS["element_set_number"]),
                                    "element_set_number", line=1,
                                    columns=L1_SPANS["element_set_number"], default=0)

    inclination = _parse_float(_slice(line2, L2_SPANS["inclination"]),
                               "inclination", line=2, columns=L2_SPANS["inclination"])
    raan = _parse_float(_slice(line2, L2_SPANS["raan"]),
                        "raan", line=2, columns=L2_SPANS["raan"])

    ecc_field = _slice(line2, L2_SPANS["eccentricity"])
    if not ecc_field.strip().isdigit():
        raise ElementParseError(
            "eccentricity",
            "must be 7 digits with an implied leading decimal point "
            "(e.g. '0006703' means 0.0006703)",
            line=2, columns=L2_SPANS["eccentricity"], raw=ecc_field)
    eccentricity = float("0." + ecc_field.strip())

    arg_perigee = _parse_float(_slice(line2, L2_SPANS["arg_perigee"]),
                               "arg_perigee", line=2, columns=L2_SPANS["arg_perigee"])
    mean_anomaly = _parse_float(_slice(line2, L2_SPANS["mean_anomaly"]),
                                "mean_anomaly", line=2, columns=L2_SPANS["mean_anomaly"])
    mean_motion_rev = _parse_float(_slice(line2, L2_SPANS["mean_motion"]),
                                   "mean_motion", line=2, columns=L2_SPANS["mean_motion"])
    rev_number = _parse_int(_slice(line2, L2_SPANS["rev_number"]),
                            "rev_number", line=2, columns=L2_SPANS["rev_number"],
                            default=0)

    return MeanElements(
        norad_id=norad1,
        epoch=epoch,
        epoch_jd=epoch_jd,
        epoch_jd_fraction=epoch_jd_fraction,
        inclination=math.radians(inclination),
        raan=math.radians(raan),
        eccentricity=eccentricity,
        arg_perigee=math.radians(arg_perigee),
        mean_anomaly=math.radians(mean_anomaly),
        mean_motion=mean_motion_rev * TWO_PI / MINUTES_PER_DAY,
        bstar=bstar,
        mean_motion_dot=ndot_rev * TWO_PI / MINUTES_PER_DAY ** 2,
        mean_motion_ddot=nddot_rev * TWO_PI / MINUTES_PER_DAY ** 3,
        name=(name.strip() if name else None) or None,
        classification=classification,
        intl_designator=intl_designator,
        ephemeris_type=ephemeris_type,
        element_set_number=element_set_number,
        rev_number_at_epoch=rev_number,
        source="tle",
    )


def parse_tle_file(text: str, *, verify_checksum: bool = True,
                   skip_bad: bool = False) -> list[MeanElements]:
    """Parse a 2-line or 3-line (named) TLE catalogue."""
    sets, _ = parse_tle_file_report(text, verify_checksum=verify_checksum,
                                    skip_bad=skip_bad)
    return sets


def parse_tle_file_report(
    text: str, *, verify_checksum: bool = True, skip_bad: bool = False
) -> tuple[list[MeanElements], list[ElementParseError]]:
    """Parse a catalogue, returning both the good element sets and the rejects.

    ``skip_bad=True`` collects failures instead of raising, for bulk ingest
    where one corrupt entry should not lose the other nine thousand. The
    failures are returned, never swallowed.
    """
    lines = [ln.rstrip("\r\n") for ln in text.splitlines()]
    # Blank lines carry nothing; '#' comments appear in Vallado's verification
    # file and in hand-maintained catalogues, and must not be read as names.
    lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]

    out: list[MeanElements] = []
    errors: list[ElementParseError] = []
    i = 0
    while i < len(lines):
        name = None
        if not lines[i].startswith(("1 ", "2 ")):
            name = lines[i]
            i += 1
        if i + 1 >= len(lines):
            err = ElementParseError("line", "file ends mid element set",
                                    line=i + 1,
                                    raw=lines[i] if i < len(lines) else None)
            if skip_bad:
                errors.append(err)
                break
            raise err
        try:
            out.append(parse_tle(lines[i], lines[i + 1], name,
                                 verify_checksum=verify_checksum))
        except ElementParseError as exc:
            if not skip_bad:
                raise
            errors.append(exc)
        i += 2
    return out, errors
