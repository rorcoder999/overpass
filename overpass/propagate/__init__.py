"""Propagation and reference frames.

:mod:`sgp4_wrapper` is the production path. :mod:`kepler` and :mod:`j2` are
educational and are never used for a reported answer -- see CLAUDE.md rule 2.
"""

from .frames import (
    DEFAULT_EOP,
    EOP,
    Frame,
    FrameError,
    Geodetic,
    ITRFState,
    PEFState,
    State,
    TEMEState,
    ecef_to_geodetic,
    geodetic_to_ecef,
    gmst,
    itrf_to_geodetic,
    julian_date,
    pef_to_itrf,
    subpoint,
    teme_to_itrf,
    teme_to_pef,
)
from .sgp4_wrapper import (
    EpochAge,
    PropagationError,
    SGP4Propagator,
    StaleElementsWarning,
    describe_epoch_age,
    propagator_from_tle,
)

__all__ = [
    "SGP4Propagator",
    "PropagationError",
    "StaleElementsWarning",
    "EpochAge",
    "describe_epoch_age",
    "propagator_from_tle",
    "Frame",
    "FrameError",
    "State",
    "TEMEState",
    "PEFState",
    "ITRFState",
    "Geodetic",
    "EOP",
    "DEFAULT_EOP",
    "julian_date",
    "gmst",
    "teme_to_pef",
    "pef_to_itrf",
    "teme_to_itrf",
    "itrf_to_geodetic",
    "ecef_to_geodetic",
    "geodetic_to_ecef",
    "subpoint",
]
