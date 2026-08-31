"""The interface everything downstream of "position over time" depends on.

This protocol is the seam that makes balloon mode a reuse rather than a
duplicate. :class:`~overpass.propagate.sgp4_wrapper.SGP4Propagator` and
:class:`~overpass.balloon.trajectory.BalloonTrajectory` are completely
different underneath -- one is a mean-element analytic theory, the other is an
interpolated table of positions -- but they expose the same two methods, so
every module after this point works on both without knowing which it has:

* :func:`overpass.observe.look_angles` -- azimuth, elevation, range, range rate
* :class:`overpass.observe.PassFinder` -- root-found acquisition and loss
* :func:`overpass.link.sweep_pass` -- margin across the window
* :func:`overpass.link.doppler_curve` -- the S-curve

A balloon is not orbiting and never will be, but "here is a position over
time, in a tagged frame" is all any of those need. Making that explicit as a
protocol -- rather than leaving it as an accident of duck typing -- is what
stops the two paths drifting apart the first time somebody fixes a bug in one
of them.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, Sequence, runtime_checkable

from .frames import State


@runtime_checkable
class PositionSource(Protocol):
    """Anything that can say where an object is at a given time.

    The returned :class:`~overpass.propagate.frames.State` carries its own
    frame tag, so a source is free to work natively in TEME (SGP4) or in ITRF
    (a balloon) and the consumer does not have to care -- the frame conversion
    is the state's business, not the caller's.
    """

    @property
    def name(self) -> str:
        """Human-readable label for tables and plots."""

    @property
    def norad_id(self) -> int:
        """Catalogue number, or 0 for something that has no catalogue entry."""

    def at(self, when: datetime) -> State:
        """State at a single time."""

    def at_many(self, times: Sequence[datetime]) -> State:
        """State at many times. This is the fast path; ``at`` delegates to it."""

    def epoch_age(self, when: datetime):
        """How old the source data is at ``when``.

        For SGP4 this is the element-set age. For a balloon it is the age of
        the last telemetry point, which matters for exactly the same reason:
        a prediction from stale data is wrong in a way that looks fine.
        """
