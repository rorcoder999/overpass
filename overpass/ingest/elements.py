"""Format-agnostic SGP4 mean-element set.

Both the TLE parser and the OMM parser produce this type, so everything
downstream of ingest is blind to which wire format the elements arrived in.

Units, per CLAUDE.md rule 9: angles are radians. Rates are per minute, which
is SGP4's native time unit -- keeping them there avoids a round trip through
seconds that would cost precision for no benefit. Degrees and rev/day are
available as properties at the boundary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone

TWO_PI = 2.0 * math.pi
MINUTES_PER_DAY = 1440.0

#: Epoch age past which pass timing starts to visibly degrade.
EPOCH_AGE_WARN_DAYS = 3.0
#: Epoch age past which predictions should not be trusted for planning.
EPOCH_AGE_STALE_DAYS = 7.0


class ElementParseError(ValueError):
    """Raised when a TLE/OMM field cannot be parsed.

    Always names the field and, for TLEs, the 1-indexed column span, so a bad
    element set produces a diagnosable error rather than a silent bad orbit.
    """

    def __init__(self, field: str, detail: str, *, line: int | None = None,
                 columns: tuple[int, int] | None = None, raw: str | None = None):
        self.field = field
        self.detail = detail
        self.line = line
        self.columns = columns
        self.raw = raw
        where = f"field {field!r}"
        if line is not None:
            where += f" on line {line}"
        if columns is not None:
            where += f" columns {columns[0]}-{columns[1]}"
        msg = f"{where}: {detail}"
        if raw is not None:
            msg += f" (got {raw!r})"
        super().__init__(msg)


class ChecksumError(ElementParseError):
    """A TLE line's modulo-10 checksum does not match its contents."""


@dataclass(frozen=True)
class MeanElements:
    """SGP4 mean elements at epoch.

    These are *mean* elements in the sense of Brouwer theory as modified by
    SGP4's drag model. They are not osculating elements and must not be fed to
    a two-body propagator and expected to agree with reality; see
    ``propagate/kepler.py`` for what that costs.
    """

    norad_id: int
    epoch: datetime                 # timezone-aware UTC

    inclination: float              # rad
    raan: float                     # rad
    eccentricity: float             # dimensionless
    arg_perigee: float              # rad
    mean_anomaly: float             # rad
    mean_motion: float              # rad/min  (SGP4 "no_kozai")

    bstar: float = 0.0              # 1/earth radii
    mean_motion_dot: float = 0.0    # rad/min^2  (ndot/2 as carried in the TLE)
    mean_motion_ddot: float = 0.0   # rad/min^3  (nddot/6 as carried in the TLE)

    #: Julian date of the epoch, split into whole days and fraction. Optional
    #: because it is only ever a precision refinement of ``epoch``: a datetime
    #: rounds to the microsecond, and 1 microsecond of epoch error grows into
    #: sub-millimetre position error over years of propagation, which is enough
    #: to miss Vallado's published verification tolerance on the most extreme
    #: case. Parsers that know the exact decimal day fill these in.
    epoch_jd: float | None = None
    epoch_jd_fraction: float | None = None

    name: str | None = None
    classification: str = "U"
    intl_designator: str = ""
    ephemeris_type: int = 0
    element_set_number: int = 0
    rev_number_at_epoch: int = 0
    source: str = "unknown"         # e.g. "tle", "omm-json", "omm-xml"

    def __post_init__(self) -> None:
        if self.epoch.tzinfo is None:
            raise ElementParseError("epoch", "naive datetime; must be timezone-aware UTC")
        if not 0.0 <= self.eccentricity < 1.0:
            raise ElementParseError(
                "eccentricity", "must be in [0, 1) for SGP4", raw=str(self.eccentricity))
        if self.mean_motion <= 0.0:
            raise ElementParseError(
                "mean_motion", "must be positive", raw=str(self.mean_motion))

    # --- boundary conversions -------------------------------------------

    @property
    def inclination_deg(self) -> float:
        return math.degrees(self.inclination)

    @property
    def raan_deg(self) -> float:
        return math.degrees(self.raan)

    @property
    def arg_perigee_deg(self) -> float:
        return math.degrees(self.arg_perigee)

    @property
    def mean_anomaly_deg(self) -> float:
        return math.degrees(self.mean_anomaly)

    @property
    def revs_per_day(self) -> float:
        return self.mean_motion * MINUTES_PER_DAY / TWO_PI

    @property
    def period_minutes(self) -> float:
        return TWO_PI / self.mean_motion

    # --- epoch age ------------------------------------------------------

    def epoch_age_days(self, at: datetime | None = None) -> float:
        """Days from the element epoch to ``at`` (default: now). Signed."""
        if at is None:
            at = datetime.now(timezone.utc)
        if at.tzinfo is None:
            raise ValueError("epoch_age_days requires a timezone-aware datetime")
        return (at - self.epoch).total_seconds() / 86400.0

    def epoch_age_status(self, at: datetime | None = None) -> str:
        """``"fresh"`` | ``"aging"`` | ``"stale"`` for the given time."""
        age = abs(self.epoch_age_days(at))
        if age >= EPOCH_AGE_STALE_DAYS:
            return "stale"
        if age >= EPOCH_AGE_WARN_DAYS:
            return "aging"
        return "fresh"
